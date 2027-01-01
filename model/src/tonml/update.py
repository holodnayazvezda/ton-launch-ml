"""Turn completed, sealed TON Center windows into calibration examples and comparable forecasts."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256

from ton_ml_curve_marks import mark_curve

from . import adaptive
from .barriers import market_key
from .core import DATA, END, OBSERVE, digest, encode, iso, read, require
from .inference import make_prefix
from .mark_plan import COST, HOLD, LAG, STAKE
from .mark_runtime import load_model, quote
from .market import FACTORY, market_inputs, market_scores
from .score import predict_head
from .verify import check_fields, lines

ROOT = DATA / "ton_ml_windows"
PROSPECTIVE = "40c8ade54882bcc09ba519d40976d24a197e953c9a1150ef9a131277922361b0"
ID = re.compile(r"[0-9]{8}T[0-9]{6}Z_[0-9]{8}T[0-9]{6}Z")
SECONDS = OBSERVE + LAG + HOLD + 1
START = OBSERVE + LAG
NS = 10**9
INVALID_PRICE = {
    "migration_before_entry",
    "migration_during_hold",
    "entry_reaches_reserved_region",
    "reserved_region_before_entry",
    "reserved_region_during_hold",
    "impact_reaches_reserved_region",
    "initial_buy_unverified",
}


def config():
    result = read(adaptive.ROOT / "prospective.json", PROSPECTIVE)
    require(result["plan_sha256"] == adaptive.PLAN, "Changed independent test design")
    return result


def directory(name):
    require(
        type(name) is str and ID.fullmatch(name), "Expected two UTC stamps separated by an underscore"
    )
    root = ROOT / name
    require(root.resolve() == root and root.is_dir(), "Missing or redirected collection")
    return root


def label(launch, flow):
    require(
        launch["covered_seconds"] == SECONDS and all(0 <= e["age_seconds"] < SECONDS for e in flow),
        "Wrong price horizon",
    )
    mark = mark_curve(launch, flow, decision=OBSERVE, lag=LAG, hold=HOLD, size=STAKE, extra_cost=COST)
    net = mark["net_impact"]
    reason = mark["reason_impact"]
    require(
        (net is None and reason in INVALID_PRICE)
        or (net is not None and reason is None and net == mark["proceeds_impact"] - STAKE - COST),
        f"Unsupported price observation {reason}",
    )
    active = int(any(START <= e["age_seconds"] < SECONDS - 1 for e in flow))
    win = int((net or 0) > 0)
    require(win <= active, "Static market cannot produce a positive quote")
    return dict(
        net=net,
        reason=reason,
        entry_tie=mark["entry_same_second"],
        exit_tie=mark["exit_same_second"],
        targets=dict(win=win, active=active, loss_or_missing=int(net is None or net * 5 <= -STAKE)),
    )


def check_archived_pages(root, stage, inventory, records):
    """Confirm the stored response bytes against the request ledger without loading a BOC library."""
    pages = root / stage / "pages"
    expected = inventory["pages"]
    stored = [r for r in records if r["status"] == "stored"]
    require(
        len(stored) == len(expected) and {r["key"] for r in stored} == set(expected),
        "Missing raw page reference",
    )
    total = 0
    for r in stored:
        key = r["key"]
        require(key == sha256(expected[key].encode()).hexdigest(), "Page and query differ")
        path = pages / (key + ".json.gz")
        require(
            path.resolve() == path
            and path.is_file()
            and path.stat().st_size == r["packed_bytes"]
            and digest(path) == r["sha256"],
            "Corrupt raw archive",
        )
        total += r["packed_bytes"]
    require(total == inventory["cache_bytes"], "Different archive size")


def header(name, pin=None):
    """Check all captured file digests, including failed input and outcome rows."""
    root = directory(name)
    flags = read(root / "results.json")
    stamp = digest(root / "commitment.json")
    require(pin is None or stamp == pin, "Unexpected window commitment")
    commit = read(root / "commitment.json", flags["commitment_sha256"])
    plan = read(root / "plan.json", commit["plan_sha256"])
    inputs = read(root / "inputs.json", commit["inputs_sha256"])
    start, end = [
        int(datetime.strptime(v, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp())
        for v in name.split("_")
    ]
    check_fields(
        plan,
        window=name,
        network="ton-mainnet",
        factory=FACTORY,
        observation_seconds=OBSERVE,
        entry_lag_seconds=LAG,
        hold_seconds=HOLD,
        start_utc=start,
        end_utc_exclusive=end,
    )
    require(
        adaptive.INITIAL <= start < end <= start + 86400, "Window predates model update or is too long"
    )
    check_fields(
        commit,
        window=name,
        study="both",
        count=inputs["prefixes"],
        prefixes_sha256=digest(root / "prefixes.jsonl"),
        forecasts_sha256=digest(root / "forecasts.jsonl"),
        additional_sha256=digest(root / "additional.jsonl"),
    )
    check_fields(
        flags,
        window=name,
        covered_seconds=SECONDS,
        forecasts=commit["count"],
        unknown_inputs=inputs["unknown"],
    )
    require(
        inputs["deployments"] == commit["count"] + inputs["excluded"]
        and flags["launches"] + flags["unknown_outcomes"] == commit["count"],
        "Lost cases in a window",
    )
    for record, expected in (
        (inputs, ("prefixes", "observations", "factory", "exclusions")),
        (flags, ("launches", "events", "outcome_exclusions")),
    ):
        for k in expected:
            f = k + ".jsonl"
            require(digest(root / f) == record["files"][f], "Changed window data " + k)
    earliest = commit["sealed_utc_ns"]
    latest = earliest
    for stage, report in (("first", inputs), ("late", flags)):
        path = root / stage / "requests.jsonl"
        if not path.exists():
            require(
                stage == "late" and not commit["count"] and not report["inventory"]["requests"],
                "Missing time log",
            )
            continue
        require(digest(path) == report["inventory"]["requests_sha256"], "Changed time log")
        records = lines(path)
        require(len(records) == report["inventory"]["requests"], "Unexpected request count")
        check_archived_pages(root, stage, report["inventory"], records)
        for r in records:
            require(
                r["finished_ns"] >= r["start_ns"]
                and (
                    r["finished_ns"] <= earliest
                    if stage == "first"
                    else r["start_ns"] >= earliest and r["commitment_sha256"] == stamp
                ),
                "Broken forecast chronology",
            )
            latest = max(r["finished_ns"], latest)
    return dict(
        window=name,
        start=start,
        end=end,
        commitment=stamp,
        results=digest(root / "results.json"),
        count=commit["count"],
        deployments=inputs["deployments"],
        failed_requests=inputs["failed_requests"],
        unknown_inputs=inputs["unknown"],
        excluded=inputs["excluded"],
        unknown_outcomes=flags["unknown_outcomes"],
        ready=flags["ready"],
        sealed_at=iso(earliest // NS),
        available_at=(latest + NS - 1) // NS,
    )


def observations(name, pin=None, model_dir=None):
    """Reconstruct each input and compute the target only from the subsequent acquisition."""
    root = directory(name)
    source = header(name, pin)
    models = {k: load_model(latest=k == "latest") for k in ("quote", "latest")}
    update = adaptive.load(model_dir)
    versions = {k: v[1] for k, v in models.items()}
    require(versions == read(root / "commitment.json")["model_sha256"], "Different forecast versions")
    versions["adaptive"] = update[1]
    source["versions"] = versions
    prefixes = lines(root / "prefixes.jsonl")
    locked = lines(root / "forecasts.jsonl")
    adjusted = lines(root / "additional.jsonl")
    require(len(prefixes) == len(locked) == len(adjusted) == source["count"], "Model coverage changed")
    extra = {r["jetton"]: r for r in adjusted}
    require(len(extra) == len(adjusted), "Repeated additional forecast")
    # Verify the dated model estimates before joining price data.
    scored = {}
    for x, f in zip(prefixes, locked, strict=True):
        features = market_inputs(x)
        a = features["jetton"]
        require(
            a not in scored
            and f["jetton"] == a == extra[a]["jetton"]
            and f["prefix_sha256"] == extra[a]["prefix_sha256"] == sha256(encode(x)).hexdigest()
            and f["activation_utc"] == features["t0"],
            "Invalid forecast identity",
        )
        require(set(f["models"]) == set(models), "Missing comparison model")
        for k, m in models.items():
            require(quote(x, *m) == f["models"][k], "Original quote changed")
        require(adaptive.predict(x, *update) == extra[a], "Residual probability changed")
        prior = market_scores(models["quote"][0], features)
        reserve = predict_head(models["quote"][0]["references"]["reserve_momentum"], features)
        d = adaptive.design(features, prior)
        scored[a] = dict(
            prefix=x,
            row=d,
            group=market_key(features),
            forecasts={**f["models"], "adaptive": extra[a]},
            reserve_probability=reserve,
            reserve_momentum=features["reserve_momentum"],
        )
    market = lines(root / "launches.jsonl")
    launches = {r["account"]: r for r in market}
    lost = lines(root / "outcome_exclusions.jsonl")
    missing = {r["jetton"]: r for r in lost}
    require(
        len(launches) == len(market)
        and len(lost) == len(missing) == source["unknown_outcomes"]
        and set(launches).isdisjoint(missing)
        and set(launches) | set(missing) == set(scored),
        "Unexplained loss of cases",
    )
    trades = defaultdict(list)
    ids = set()
    for e in lines(root / "events.jsonl"):
        require(
            e["account"] in launches and e["transaction_hash"] not in ids,
            "Unbound or duplicate exchange",
        )
        ids.add(e["transaction_hash"])
        trades[e["account"]].append(e)
    results = []
    for a, s in scored.items():
        if a in missing:
            results.append(dict(**s, covered=False, missing=missing[a]["reason"]))
            continue
        l = launches[a]
        flow = trades[a]
        require(
            source["start"] <= l["factory_tx"]["chain_utc"] < source["end"]
            and l["activation_utc"] == s["row"]["t0"]
            and make_prefix(l, flow, FACTORY) == s["prefix"],
            "Outcome contains a revised first minute",
        )
        results.append(dict(**s, covered=True, **label(l, flow)))
    return source, sorted(results, key=lambda r: (r["row"]["t0"], r["row"]["jetton"]))


def training_data(source, records):
    require(
        source["ready"]
        and source["count"]
        and not source["unknown_inputs"]
        and not source["unknown_outcomes"],
        "Partial or empty window cannot update weights",
    )
    rows = []
    for r in records:
        require(r["covered"], "Unavailable observation in training")
        q = r["forecasts"]["quote"]
        rows.append(
            dict(
                **r["row"],
                period=source["window"],
                net=r["net"],
                targets=r["targets"],
                watch=q["status"].startswith("watch"),
                value_gate=q["status"] == "watch_positive_estimate",
            )
        )
    require(len(rows) == source["count"], "Missing feedback")
    return rows


def replay_inputs(sources, cutoff):
    rows = []
    last = adaptive.INITIAL
    for s in sources:
        name = s["window"]
        root = directory(name)
        run = stored_model(root)
        source, current = observations(name, s["commitment"], run)
        require(
            source == s and source["start"] >= last and source["available_at"] <= cutoff,
            "Overlapping or premature incremental training",
        )
        rows.extend(training_data(source, current))
        last = s["end"]
    require(all(r["t0"] + END <= cutoff for r in rows), "New outcomes not yet mature")
    return rows


def stored_model(root):
    copied = root / "adaptive_model"
    if not copied.exists():
        return None
    require(copied.is_dir() and copied.resolve() == copied, "Redirected adaptive weights")
    return copied
