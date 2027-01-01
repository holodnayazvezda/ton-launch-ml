"""Offline Uranus v3.1 price scenarios at four order sizes. No trading or model fitting.

Portable check and summary reconstruction, requiring only stdlib and the release files

    python3 -m tonml.sizes

Full offline replay, requiring the original archives and locally cached packages

    uv run --offline --python 3.13 --with pytoniq-core==0.2.1 --with duckdb==2.0.1 \
      python -m tonml.sizes --replay

Use --build to publish missing output files. Existing releases are never replaced.
load_rows(split=None, size_nanoton=None) returns one dict per (launch, size).
Missing prices are None. Positive and negative signs use integer nanotons after
both curve fees and a single fixed extra debit. strict180 is a conditional
request replay, never a wallet observation.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import re
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO, StringIO

from .core import (
    DATA,
    END,
    HOME,
    OBSERVE,
    ROOT,
    TON,
    digest,
    encode,
    put,
    read,
    require,
    utc,
)
from .mark_plan import CHECKPOINT, COST, HOLD, LAG, SOURCE_DIRS, STAKE

OUT = HOME / "sizes"
LABELS = OUT / "labels.csv.gz"
SUMMARY = OUT / "summary.json"
PLAN_SHA = "03572ea4e28b0ad0dc10a3d002a28290e76b898a4f4e685d41d8827f54f4ffb7"
LABELS_SHA = "0a4b165ef7712be2374729b216eb34ead21d3d5e387e9eda54706e843ea5e956"
SIZES = (100_000_000, 250_000_000, 500_000_000, 1_000_000_000)
SPLITS = ("development", "later", "dec13", "dec24")
ENTRY = OBSERVE + LAG
EXIT = ENTRY + HOLD
TABLES = CHECKPOINT / "tables"
RELEASE = CHECKPOINT / "release"
INDEXED = {"jun_jul": SOURCE_DIRS[0], "aug_nov": SOURCE_DIRS[1]}
NATIVE = {"dec13": DATA / "ton_uranus_more", "dec24": DATA / "ton_ml_native_1224"}
STRICT = {
    "jun_jul": "indexed_costs/jun_jul.jsonl",
    "aug_nov": "indexed_costs/aug_nov.jsonl",
    "dec13": "native_costs/development.jsonl",
    "dec24": "forward_1224/curve.jsonl",
}
FIELDS = (
    "split",
    "source",
    "jetton",
    "t0",
    "size_nanoton",
    "eligible",
    "immediate_nanoton",
    "credit_nanoton",
    "active",
    "entry_tie",
    "exit_tie",
    "net_main",
    "reason",
    "strict180",
    "strict_reason",
)
TEXT = {"source", "split", "jetton", "reason", "strict_reason"}
ADDRESS = re.compile("0:[0-9A-F]{64}")
RANGES = {
    "development": (utc("2026-06-01"), utc("2026-10-01")),
    "later": (utc("2026-10-01"), utc("2026-11-28")),
    "dec13": (utc("2026-12-13"), utc("2026-12-24")),
    "dec24": (utc("2026-12-24"), utc("2026-12-28")),
}
PILOT = utc("2026-11-16")
MAX_RAW = 32_000_000


def plan():
    doc = read(OUT / "plan.json", PLAN_SHA)
    require(
        tuple(doc["sizes_nanoton"]) == SIZES
        and doc["extra_cost_nanoton"] == COST
        and tuple(doc["columns"]) == FIELDS
        and STAKE == SIZES[0]
        and (OBSERVE, ENTRY, EXIT) == (60, 65, 245),
        "Changed size study",
    )
    return doc


def minute_terms(parameters, events, size_nanoton):
    """Return only minute-one terms. credit_nanoton is the *other* credit needed to profit."""
    from .market import breakeven

    require(type(size_nanoton) is int and size_nanoton in SIZES, "Unregistered size")
    early = [e for e in events if e["age_seconds"] < OBSERVE]
    require(
        all(type(e["age_seconds"]) is int and e["age_seconds"] >= 0 for e in early)
        and all(
            a["transaction_lt"] < b["transaction_lt"]
            and a["age_seconds"] <= b["age_seconds"]
            for a, b in itertools.pairwise(early)
        ),
        "Invalid prefix order",
    )
    migrated = any(e["graduated"] for e in early)
    supply = early[-1]["circulating_supply_raw"] if early else 0
    raised = early[-1]["raised_funds_nanoton"] if early else 0
    require(
        type(supply) is int
        and type(raised) is int
        and 0 <= supply < parameters["alpha"]
        and raised >= 0,
        "Invalid prefix reserves",
    )
    immediate, credit = breakeven(
        parameters, supply, raised, stake=size_nanoton, cost=COST
    )
    eligible = immediate is not None and not migrated
    return {
        "eligible": int(eligible),
        "immediate_nanoton": immediate if eligible else None,
        "credit_nanoton": credit if eligible else None,
    }


def _csv(path, expected):
    require(digest(path) == expected, "Modified source: " + path.name)
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def references(doc):
    """Read the exact frozen training cohort and parity checks. Never open a future dataset."""
    for file, expected in doc["code_sha256"].items():
        require(
            digest(ROOT / file) == expected, "Changed replay implementation: " + file
        )
    index = read(TABLES / "index.json", doc["index_sha256"])
    release = read(RELEASE / "metrics.json", doc["metrics_sha256"])
    files = index["files"]
    prior = {
        r["jetton"]: int(r["t0"])
        for r in _csv(TABLES / "excluded.csv", files["excluded.csv"])
        if r["reason"] == "prior_pilot"
    }
    require(
        len(prior) == doc["universe"]["exclude_prior_pilots"], "Unexpected pilot set"
    )
    expected = {}
    for key in SPLITS:
        xp = TABLES / (key + "_features.csv")
        yp = (TABLES if key == "development" else RELEASE) / (key + "_labels.csv")
        ysha = files[yp.name] if key == "development" else release["label_sha256"][key]
        previous = None
        n = 0
        for x, y in zip(_csv(xp, files[xp.name]), _csv(yp, ysha), strict=True):
            a, t = x["jetton"], int(x["t0"])
            f = int(x["factory_utc"])
            start, end = RANGES[key]
            require(
                a == y["jetton"]
                and t == int(y["t0"])
                and x["project"] == "uranus"
                and a not in expected
                and a not in prior
                and (previous is None or previous < (t, a))
                and start <= t < t + END <= end
                and f <= t
                and not PILOT <= f < PILOT + 86400,
                "Unregistered, repeated or misaligned activation",
            )
            require(
                (x["source"] == key if key in NATIVE else x["source"] in INDEXED),
                "Source does not match cohort",
            )
            previous = (t, a)
            # Keep only the fields needed for independent baseline checks.
            expected[a] = {
                "split": key,
                "source": x["source"],
                "t0": t,
                "factory_utc": f,
                "factory": x["factory_hash"],
                "fee": int(x["base_fee_bps"]),
                "eligible": int(x["no_entry"] == x["graduated_60s"] == "0"),
                "immediate_loss": float(x["immediate_loss"]),
                "possible": int(x["possible_on_curve"]),
                "credit": float(x["required_credit_ton"]),
                "label": y,
            }
            n += 1
        require(
            n == index["counts"][key] == doc["universe"]["splits"][key],
            "Changed split size",
        )
    for name, relative in STRICT.items():
        path = HOME / relative
        require(
            digest(path) == doc["strict_sha256"][relative], "Changed strict baseline"
        )
        with path.open("rb") as stream:
            for record in map(json.loads, stream):
                row = expected.get(record["account"])
                if row is None or row["source"] != name:
                    continue
                t = row["t0"]
                require(
                    "strict" not in row
                    and record["activation_utc"] == t
                    and record["base_fee_bps"] == row["fee"]
                    and record["factory_transaction_hash"] == row["factory"]
                    and record["decision_utc"] == t + OBSERVE
                    and record["entry_utc"] == t + ENTRY
                    and record["exit_utc_180"] == t + EXIT
                    and record["position_nanoton"] == STAKE
                    and record["extra_cost_nanoton"] == COST,
                    "Misaligned strict reference",
                )
                row["activation"] = record["activation_hash"]
                row["strict"] = record["net_180"]
                row["strict_reason"] = record["reason_180"]
    require(
        len(expected) == doc["universe"]["activation_count"]
        and all("strict" in r for r in expected.values()),
        "Incomplete strict reference coverage",
    )
    return expected, prior, index["sha256_sources"]


def _verify_launch(x, name, launch):
    require(
        name == x["source"]
        and launch["activation_utc"] == x["t0"]
        and launch["covered_seconds"] >= END
        and launch["factory_tx"]["chain_utc"] == x["factory_utc"]
        and launch["factory_tx"]["hash"] == x["factory"]
        and launch["parameters"]["base_fee_bps"] == x["fee"]
        and (
            launch["activation_hash"]
            if name in NATIVE
            else launch["activation_tx"]["hash"]
        )
        == x["activation"],
        "Launch identity or coverage differs from the original split",
    )


def _strict(params, loader, t0):
    """Check the real request stream once. Only the inserted buy/sale varies by size."""
    from ton_dedust import EvidenceError
    from ton_uranus_replay import replay_path

    try:
        steps = loader()
    except EvidenceError as exc:
        return {size: (None, str(exc)) for size in SIZES}
    out = {}
    for size in SIZES:
        try:
            path = replay_path(params, steps, t0 + ENTRY, t0 + EXIT, size)
        except EvidenceError as exc:
            out[size] = (None, str(exc))
            continue
        proceeds = path["exit_net_curve_nanoton"]
        require(
            path["entry_gross_nanoton"] == size
            and type(proceeds) is int
            and proceeds > 0
            and type(path["curve_fees_nanoton"]) is int
            and path["curve_fees_nanoton"] >= 0,
            "Unexpected strict position, proceeds or fee",
        )
        out[size] = (proceeds - size - COST, None)
    return out


def _check_base(row, x, mark):
    ref = x["label"]
    require(
        row["size_nanoton"] == STAKE
        and row["eligible"] == x["eligible"]
        and -(row["immediate_nanoton"] or 0) / STAKE == x["immediate_loss"]
        and int(row["credit_nanoton"] is not None) == x["possible"]
        and (row["credit_nanoton"] or 0) / TON == x["credit"],
        "Baseline minute terms differ",
    )
    require(
        all(row[k] == int(ref[k]) for k in ("active", "entry_tie", "exit_tie"))
        and row["net_main"] == (int(ref["net_main"]) if ref["net_main"] else None)
        and row["reason"] == (ref["reason"] or None)
        and mark["net_plain"] == (int(ref["net_plain"]) if ref["net_plain"] else None),
        "Baseline quote differs",
    )
    require(
        (row["strict180"], row["strict_reason"]) == (x["strict"], x["strict_reason"]),
        "Baseline strict replay differs",
    )


def _decode(x, launch, events, strict):
    import ton_ml_curve_marks as curve

    require(launch["covered_seconds"] > EXIT, "Incomplete price coverage")
    tape = [e for e in events if e["age_seconds"] <= EXIT]
    curve.verify_events(launch, tape)
    early = [e for e in tape if e["age_seconds"] < OBSERVE]
    active = int(any(ENTRY <= e["age_seconds"] < EXIT for e in tape))
    for size in SIZES:
        terms = minute_terms(launch["parameters"], early, size)
        mark = curve.mark_curve(
            launch,
            tape,
            decision=OBSERVE,
            lag=LAG,
            hold=HOLD,
            size=size,
            extra_cost=COST,
        )
        net, reason = mark["net_impact"], mark["reason_impact"]
        require(
            mark["entry_utc"] == x["t0"] + ENTRY
            and mark["exit_utc"] == x["t0"] + EXIT
            and (net is None) == bool(reason)
            and (net is None or net == mark["proceeds_impact"] - size - COST),
            "Invalid quote result",
        )
        s, problem = strict[size]
        row = {
            "split": x["split"],
            "source": x["source"],
            "jetton": launch["account"],
            "t0": x["t0"],
            "size_nanoton": size,
            **terms,
            "active": active,
            "entry_tie": int(mark["entry_same_second"]),
            "exit_tie": int(mark["exit_same_second"]),
            "net_main": net,
            "reason": reason,
            "strict180": s,
            "strict_reason": problem,
        }
        if size == STAKE:
            _check_base(row, x, mark)
        yield row


def _indexed(ar, source, manifest, expected, pilot):
    period = ar.idx.PERIODS[source]
    require(
        period.root == INDEXED[source]
        and manifest["evidence"] == ar.idx.EVIDENCE
        and period.start == manifest["start_utc"]
        and period.end == manifest["end_utc_exclusive"]
        and period.end <= RANGES["later"][1],
        "Invalid index coverage",
    )
    for launch, txs, events in ar.accounts(period, manifest):
        a = launch["account"]
        if a in pilot:
            require(
                PILOT <= launch["factory_tx"]["chain_utc"] < PILOT + 86400
                and pilot.pop(a) == launch["activation_utc"],
                "Unexpected pilot exclusion",
            )
            continue
        x = expected.pop(a)
        _verify_launch(x, source, launch)
        trades = ar.checked_ledger(launch, txs, events)
        params = ar.CurveParameters(**launch["parameters"])
        end = x["t0"] + EXIT

        def loader(params=params, txs=txs, trades=trades, a=a, end=end):
            return ar.checked_index_steps(params, txs, trades, a, end)

        strict = _strict(params, loader, x["t0"])
        yield from _decode(x, launch, events, strict)


def _native(ar, name, root, expected, sha):
    import ton_ml_curve_audit as native
    from ton_uranus_replay import checked_steps

    require(digest(root / "manifest.json") == sha, "Different native source")
    source, manifest = native._source(root)
    require(
        (manifest["start_factory_utc"], manifest["end_factory_utc_exclusive"])
        == RANGES[name],
        "Unregistered native window",
    )
    pages = {}
    candidates, heads = native._factory(root, source, manifest, pages)
    launches_hash = sha256()
    events_hash = sha256()
    for candidate in candidates:
        a = candidate["destination"]
        x = expected.pop(a)
        launch, raw, history = native._prefix(root, source, candidate, pages, heads[a])
        _verify_launch(x, name, launch)
        require(
            launch["native_head_matched"]
            and launch["status"] == "native_30m"
            and not launch["decode_gaps"],
            "Incomplete native history",
        )
        launches_hash.update(encode(launch))
        for event in raw["events"]:
            events_hash.update(encode(event))
        read_prefix = native.checked_loader(
            raw, lambda _a, end, txs=history: [tx for tx in txs if tx.now <= end]
        )
        end = x["t0"] + EXIT
        txs = read_prefix(a, end)
        params = ar.CurveParameters(**launch["parameters"])

        def loader(params=params, txs=txs, a=a, end=end):
            return checked_steps(params, txs, a, end)

        strict = _strict(params, loader, x["t0"])
        yield from _decode(x, launch, raw["events"], strict)
    require(
        pages == manifest["pages"]
        and launches_hash.hexdigest() == manifest["files"]["launches.jsonl"]
        and events_hash.hexdigest() == manifest["files"]["events.jsonl"],
        "Native pages or reconstructed tables differ",
    )


def rebuild():
    """Reconstruct in a single process. No archive downloader is instantiated."""
    import ton_ml_indexed_replay as ar

    doc = plan()
    expected, pilot, sha = references(doc)
    ar.verified_library()
    rows = []
    for source, root in INDEXED.items():
        manifest = read(root / "manifest.json", sha[source])
        rows.extend(_indexed(ar, source, manifest, expected, pilot))
    for name, root in NATIVE.items():
        rows.extend(_native(ar, name, root, expected, sha[name]))
    require(
        not expected and not pilot and len(rows) == doc["universe"]["label_count"],
        "Incomplete scenarios",
    )
    rows.sort(
        key=lambda r: (
            SPLITS.index(r["split"]),
            r["t0"],
            r["jetton"],
            r["size_nanoton"],
        )
    )
    return rows


def _pack(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _gzip(raw):
    stream = BytesIO()
    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, compresslevel=7) as f:
        f.write(raw)
    return stream.getvalue()


def _validate_row(row):
    split = row["split"]
    a, t, size = row["jetton"], row["t0"], row["size_nanoton"]
    require(
        split in SPLITS
        and row["source"] in (NATIVE if split in NATIVE else INDEXED)
        and (split not in NATIVE or row["source"] == split)
        and ADDRESS.fullmatch(a)
        and RANGES[split][0] <= t < t + END <= RANGES[split][1]
        and size in SIZES,
        "Invalid launch identity",
    )
    require(
        all(row[k] in (0, 1) for k in ("active", "entry_tie", "exit_tie", "eligible"))
        and row["entry_tie"] <= row["active"],
        "Invalid activity flag",
    )
    immediate = row["immediate_nanoton"]
    credit = row["credit_nanoton"]
    require(
        (immediate is not None) == bool(row["eligible"])
        and (immediate is None or -size - COST <= immediate < 0)
        and (credit is None or (row["eligible"] and credit > 0)),
        "Invalid as-of-minute inputs",
    )
    for k, reason in (("net_main", "reason"), ("strict180", "strict_reason")):
        amount = row[k]
        require(
            (amount is None) == bool(row[reason])
            and (
                amount is None
                or (amount > -size - COST and (amount <= 0 or row["active"]))
            ),
            "Unknown cash must have a reason, and known cash must be possible",
        )
    require(
        row["strict180"] is None or not (row["entry_tie"] or row["exit_tie"]),
        "Ambiguous order cannot have a strict price",
    )


def _parse(raw, counts):
    source = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))
    require(tuple(source.fieldnames) == FIELDS, "Incorrect label schema")
    rows = []
    seen = set()
    sizes = Counter()
    previous = None
    for i, record in enumerate(source):
        require(
            None not in record and all(v is not None for v in record.values()),
            "Wrong column count",
        )
        row = {
            k: (None if v == "" else v if k in TEXT else int(v))
            for k, v in record.items()
        }
        _validate_row(row)
        group = (
            row["split"],
            row["source"],
            row["t0"],
            row["jetton"],
            row["active"],
            row["entry_tie"],
            row["exit_tie"],
        )
        require(
            row["size_nanoton"] == SIZES[i % len(SIZES)], "Missing or reordered sizes"
        )
        if not i % len(SIZES):
            position = (SPLITS.index(row["split"]), row["t0"], row["jetton"])
            require(
                row["jetton"] not in seen and (previous is None or previous < position),
                "Duplicate or unsorted launch",
            )
            seen.add(row["jetton"])
            previous = position
            group_key = group
            sizes[row["split"]] += 1
        else:
            require(
                group == group_key, "Size scenarios use different records or clocks"
            )
        rows.append(row)
    require(
        len(rows) == len(seen) * len(SIZES) and dict(sizes) == counts,
        "Incomplete label cohorts",
    )
    require(_pack(rows) == raw, "Noncanonical size labels")
    return rows


def _read_bytes():
    require(not LABELS.is_symlink() and LABELS.resolve() == LABELS, "Redirected labels")
    with gzip.open(LABELS, "rb") as f:
        raw = f.read(MAX_RAW + 1)
    require(
        0 < len(raw) <= MAX_RAW and sha256(raw).hexdigest() == LABELS_SHA,
        "Changed or oversized label archive",
    )
    return raw


@lru_cache(maxsize=1)
def _decoded(raw):
    return _parse(raw, plan()["universe"]["splits"])


def load_rows(split=None, size_nanoton=None):
    """Verified labels in split, activation, address, size order. Caller owns the returned dicts."""
    require(split is None or split in SPLITS, "Unknown release split")
    require(
        size_nanoton is None or (type(size_nanoton) is int and size_nanoton in SIZES),
        "Supply integer size_nanoton from SIZES",
    )
    return [
        dict(r)
        for r in _decoded(_read_bytes())
        if (split is None or split == r["split"])
        and (size_nanoton is None or size_nanoton == r["size_nanoton"])
    ]


def _coverage(rows, key, problem):
    observed = [r[key] for r in rows if r[key] is not None]
    return {
        "known": len(observed),
        "positive": sum(v > 0 for v in observed),
        "unknown": len(rows) - len(observed),
        "eligible_known": sum(r["eligible"] and r[key] is not None for r in rows),
        "unknown_by_reason": dict(
            Counter(r[problem].split(" at ")[0] for r in rows if r[key] is None)
        ),
    }


def summarize(rows):
    """Portable event and coverage counts. No portfolio assumptions or missing-price imputation."""
    groups = {}
    for r in rows:
        groups.setdefault((r["split"], r["size_nanoton"]), []).append(r)
    stats = {}
    for split in SPLITS:
        stats[split] = {}
        for size in SIZES:
            sample = groups[split, size]
            stats[split][str(size)] = {
                "launches": len(sample),
                "eligible": sum(r["eligible"] for r in sample),
                "possible_on_curve": sum(
                    r["credit_nanoton"] is not None for r in sample
                ),
                "active": sum(r["active"] for r in sample),
                "entry_ties": sum(r["entry_tie"] for r in sample),
                "exit_ties": sum(r["exit_tie"] for r in sample),
                "quote": _coverage(sample, "net_main", "reason"),
                "strict": _coverage(sample, "strict180", "strict_reason"),
            }
    return {
        "schema": "uranus-size-labels-v1",
        "plan_sha256": PLAN_SHA,
        "csv_uncompressed_sha256": LABELS_SHA,
        "rows": len(rows),
        "unique_launches": len(rows) // len(SIZES),
        "sizes_nanoton": SIZES,
        "extra_cost_nanoton": COST,
        "entry_age_seconds": ENTRY,
        "exit_age_seconds": EXIT,
        "units": "Signed integer nanoton. Empty fields denote absence of a supported quote.",
        "source": "Indexed requests in June–November and native BOC history in December.",
        "evidence": "Conditional curve scenarios only. No observation of wallet execution or settlement.",
        "known_at_minute": [
            "size_nanoton",
            "eligible",
            "immediate_nanoton",
            "credit_nanoton",
        ],
        "splits": stats,
    }


def _save(path, raw):
    require(not path.is_symlink() and path.resolve() == path, "Redirected output")
    if path.exists():
        require(path.read_bytes() == raw, "Refusing to overwrite " + path.name)
    else:
        put(path, raw)


def run(*, build=False, replay=False):
    doc = plan()
    if build or replay:
        raw = _pack(rebuild())
        require(
            sha256(raw).hexdigest() == LABELS_SHA,
            "Recomputed labels differ from the frozen source run",
        )
        _decoded(raw)
        if build and not LABELS.exists():
            _save(LABELS, _gzip(raw))
        require(raw == _read_bytes(), "Independent replay differs")
    rows = _decoded(_read_bytes())
    report = summarize(rows)
    require(report["rows"] == doc["universe"]["label_count"], "Unexpected label count")
    payload = encode(report, pretty=True)
    if build:
        _save(SUMMARY, payload)
    require(SUMMARY.read_bytes() == payload, "Changed size summary")
    return {
        "rows": len(rows),
        "csv_sha256": LABELS_SHA,
        "summary_sha256": digest(SUMMARY),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        action="store_true",
        help="Recompute from local evidence and publish missing files",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Also reconstruct all native and indexed requests",
    )
    print(encode(run(**vars(parser.parse_args()))).decode(), end="")
