"""Training-only extension from three older TON Uranus factories.

All raw network access lives in legacy_source. This module is offline.
Separate early features from later state and price labels on disk.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from . import scenario_curve as sc
from .core import HOME, digest, encode, iso, put, read, require, utc
from .mark_plan import COST, STAKE
from .market import FULL, market_features
from .rolling_data import record

BASE = HOME / "legacy"
PLAN = "7dfc93e1e32eab6bc5b52972155db9404c12cd5716952552fd3d0354cc58501c"
VERSIONS = ("v30", "v2", "v1")
FOLDERS = ("features", "states", "paths", "origins", "exclusions")
INDEXES = {
    "v30": "c3298c67066162a98e0ae843153d52c915050120b9673dbddc3d07b18d7e3e61",
    "v2": "6bd302f058686060ca7dfde884c935f4e8f9b62f56194bdb267495996ea4a318",
    "v1": "7a27e2ff4d3fcc0711e8c1a22e64447797e80d38903f403fa51f54ab2eae2a5a",
}


def plan():
    return read(BASE / "plan.json", PLAN)


def training_example(v, features, state):
    t = features["t0"]
    require(
        v in VERSIONS
        and state["source"] == v
        and state["split"] == "training_only"
        and features["jetton"] == state["jetton"]
        and t == state["t0"]
        and utc("2025-01-01") <= t < t + 1800 <= utc("2026-11-28"),
        "Bad auxiliary launch identity or clock",
    )
    require(
        features["graduated_60s"] == state["graduated_60s"]
        and set(features) == set(FULL) | {"jetton", "t0", "graduated_60s"},
        "Invalid early input schema",
    )
    x = record(v, features, sc.net(state, STAKE), state["active"], t + 1800)
    require(
        x["eligible"] == sc.eligible(state, STAKE) and x["available"] == t + 1800,
        "Different early eligibility or clock",
    )
    return x, state


def initial_supported(launch, events):
    amount = launch["initial_buy_nanoton"]
    if not amount:
        return not events or events[0]["origin"] != "factory_initial_buy"
    return bool(
        events
        and events[0]["origin"] == "factory_initial_buy"
        and events[0]["age_seconds"] == 0
        and (
            events[0]["graduated"]
            or events[0]["amount_in"] == amount * 10000 // (10000 + launch["parameters"]["base_fee_bps"])
        )
    )


def derived(v, launch, events):
    """Build features using *only* early events. Later events can only change labels."""
    from ton_ml_curve_marks import mark_curve

    from .scenario_path import path

    x = market_features(launch, [e for e in events if e["age_seconds"] < 60])
    x = {k: x[k] for k in ("jetton", "t0", "graduated_60s", *FULL)}
    state = sc.from_events(
        launch, events, split="training_only", source=v, max_supply_raw=launch["max_supply_raw"]
    )
    training_example(v, x, state)
    history = path(launch, events, split="training_only", source=v)
    for size in sc.OLD:
        mark = mark_curve(launch, events, decision=60, lag=5, hold=180, size=size, extra_cost=COST)
        require(sc.net(state, size) == mark["net_impact"], "Legacy fee or reserve arithmetic differs")
    src = dict(
        jetton=x["jetton"],
        t0=x["t0"],
        factory=launch["factory"],
        factory_tx=launch["factory_tx"],
        activation_tx=launch["activation_tx"],
        creator=launch["request_sender"],
        init_hash=launch["init_message_hash"],
        code_check=launch["activation_code_crosscheck"],
        event_count=len(events),
        early_events=sum(e["age_seconds"] < 60 for e in events),
        last_lt=events[-1]["transaction_lt"] if events else None,
    )
    return dict(features=x, states=state, paths=history, origins=src)


def prepare(v):
    from . import legacy_source as source
    from .legacy_market import market

    design = plan()
    archive = source.Archive()
    primary = source.deployments(archive, v)
    messages = source.deployments(archive, v, all_messages=True)
    require(
        len(primary) == design["distinct_candidates"][v]
        and len(messages) == design["factory_messages"][v],
        "Changed initial candidate list",
    )
    observed = Counter()
    excluded = []
    counts = Counter()
    outputs = []
    examples = {}
    for args in source.histories(archive, primary, repeats=messages if v == "v1" else ()):
        account, tx, msg, rows, end = args
        reason = None
        if not rows:
            reason = "missing_history"
        else:
            launch, events, delta = market(v, *args)
            observed.update(delta)
            if launch is None:
                reason = "aborted_activation"
            elif not initial_supported(launch, events):
                reason = "different_initial_fee"
            else:
                item = derived(v, launch, events)
                outputs.append(item)
                # Preserve small raw examples for offline negative tests outside this workspace.
                if not events and "empty" not in examples:
                    examples["empty"] = list(args)
                if (
                    len(rows) <= 18
                    and "both" not in examples
                    and any(e["side"] == "buy" for e in events)
                    and any(e["side"] == "sell" for e in events)
                ):
                    examples["both"] = list(args)
                counts["no_trade"] += int(not events)
                counts["events"] += len(events)
                counts["early_events"] += item["origins"]["early_events"]
                counts["missing_code_crosscheck"] += int(
                    item["origins"]["code_check"] == "index_missing"
                )
                counts["eligible"] += int(sc.eligible(item["states"], STAKE))
        if reason is not None:
            excluded.append(
                dict(
                    jetton=account,
                    reason=reason,
                    factory_lt=tx["lt"],
                    factory_utc=tx["now"],
                    init_hash=msg["hash"],
                )
            )
    require(not observed["unclassified_external_messages"], "Unclassified historical contract events")
    outputs.sort(key=lambda t: (t["features"]["t0"], t["features"]["jetton"]))
    times = [a["features"]["t0"] for a in outputs]
    pages = archive.visited
    doc = dict(
        plan=PLAN,
        version=v,
        factory=source.FACTORIES[v],
        code=source.SPECS[v][1],
        messages=len(messages),
        candidates=len(primary),
        duplicate_requests=len(messages) - len(primary),
        raw_pages=len(pages),
        inputs_sha256=sha256(encode(pages)).hexdigest(),
        archive_bytes=sum(p["archive_bytes"] for p in pages.values()),
        raw_json_bytes=sum(p["unpacked_bytes"] for p in pages.values()),
        observed=dict(observed),
        kept=len(outputs),
        included=dict(counts),
        first=iso(min(times)),
        last=iso(max(times)),
        excluded=dict(Counter(r["reason"] for r in excluded)),
        files={},
    )
    files = {}
    require(set(examples) == {"empty", "both"}, "Missing compact raw transfer checks")
    raw_sample = encode(examples)
    doc["sample_sha256"] = sha256(raw_sample).hexdigest()
    files["examples.json.gz"] = gzip.compress(raw_sample, compresslevel=5, mtime=0)
    for part in FOLDERS:
        rows = excluded if part == "exclusions" else (a[part] for a in outputs)
        body = b"".join(encode(r) for r in rows)
        name = part + ".jsonl.gz"
        files[name] = gzip.compress(body, compresslevel=5, mtime=0)
        doc["files"][name] = dict(
            rows=len(body.splitlines()), bytes=len(body), sha256=sha256(body).hexdigest()
        )
    files["index.json"] = encode(doc, pretty=True)
    return doc, files


def index(v):
    require(v in VERSIONS, "Unexpected version")
    item = read(BASE / v / "index.json", INDEXES.get(v))
    config = plan()
    require(
        item["plan"] == PLAN
        and item["version"] == v
        and item["messages"] == config["factory_messages"][v]
        and item["candidates"]
        == config["distinct_candidates"][v]
        == item["kept"] + sum(item["excluded"].values()),
        "Unmatched coverage",
    )
    return item


def load_file(v, name):
    fname = name + ".jsonl.gz"
    info = index(v)["files"][fname]
    require(name in FOLDERS and 0 <= info["bytes"] <= 64000000, "Invalid compressed file")
    with gzip.open(BASE / v / fname, "rb") as f:
        raw = f.read(info["bytes"] + 1)
    require(
        len(raw) == info["bytes"] and sha256(raw).hexdigest() == info["sha256"],
        "Modified legacy evidence",
    )
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == info["rows"] == len(set(r["jetton"] for r in rows)), "Reused address")
    return rows


def examples(versions=VERSIONS):
    """Pairs (rolling record, scenario tape). Reserve the whole 1800 s before admitting a fit."""
    rows = []
    for v in versions:
        states = load_file(v, "states")
        features = load_file(v, "features")
        require(len(states) == index(v)["kept"], "Incomplete legacy table")
        rows.extend(training_example(v, x, s) for x, s in zip(features, states, strict=True))
    require(len(set(x["jetton"] for x, _ in rows)) == len(rows), "Duplicate address between versions")
    return sorted(rows, key=lambda a: (a[0]["t0"], a[0]["jetton"]))


def verify(v, *, build=False, sources=False):
    if sources or build:
        doc, files = prepare(v)
        for name, raw in files.items():
            dest = BASE / v / name
            if build and not dest.exists():
                put(dest, raw)
            if name.endswith(".gz"):
                require(
                    gzip.decompress(raw) == gzip.decompress(dest.read_bytes()), "Compressed data changed"
                )
            else:
                require(raw == dest.read_bytes(), "Regenerated metadata differs")
    d = index(v)
    with gzip.open(BASE / v / "examples.json.gz", "rb") as f:
        require(sha256(f.read(4_000_000)).hexdigest() == d["sample_sha256"], "Changed trace fixtures")
    examples_v = examples([v])
    p = load_file(v, "paths")
    o = load_file(v, "origins")
    excluded = load_file(v, "exclusions")
    for (x, s), t, r in zip(examples_v, p, o, strict=True):
        require(
            x["jetton"] == t["jetton"] == r["jetton"]
            and x["t0"] == t["t0"] == r["t0"]
            and r["factory"] == d["factory"],
            "Paths and inputs differ",
        )
    require(
        sum(x["eligible"] for x, _ in examples_v) == d["included"]["eligible"]
        and not {x["jetton"] for x in excluded}.intersection(t["jetton"] for t in o)
        and Counter(x["reason"] for x in excluded) == d["excluded"],
        "Wrong auxiliary training population",
    )
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=VERSIONS, action="append")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    for v in args.version or VERSIONS:
        d = verify(v, build=args.build, sources=args.sources)
        print(
            v,
            d["candidates"],
            "candidates",
            d["kept"],
            "validated rows",
            d["included"],
            "excluded",
            d["excluded"],
            digest(BASE / v / "index.json"),
        )


if __name__ == "__main__":
    main()
