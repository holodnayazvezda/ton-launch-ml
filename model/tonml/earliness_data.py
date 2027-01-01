"""Portable projection of verified v3.1 first minutes, independent of all later ownership data.

Only within-launch identities matter. A compact row stores the initiator as zero and each
other observed trader by first appearance. Neither future event counts nor labels enter a feature.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from hashlib import sha256

from . import earliness as e
from . import price_data as ds
from . import rolling
from . import rolling_data as rd
from . import scenario_path as sp
from .core import HOME, TON, digest, encode, put, read, require, save, utc

SEAL = "0a1979bcd79bd3782365ad53c12c94b4089e88c6f408f95b5ebf0b755bbd37f2"
FILE = "minutes.jsonl.gz"
MAX_RAW = 40_000_000
COLUMNS = (
    "age",
    "lt",
    "owner_ordinal",
    "operation",
    "quote",
    "jettons",
    "supply",
    "raised",
    "graduated",
)
TARGETS = tuple(e.p.column(TON, k) for k in e.LEVELS)
INPUTS = HOME / "marks_v2" / "tables"
REFERENCE = e.p.BASE / "fits" / "current"
ORIGINS = (("buy", "factory_initial_buy"), ("buy", "ordinary_trade"), ("sell", "ordinary_trade"))
JUNE = utc("2026-06-12")
NOVEMBER = utc("2026-11-28")
OMIT = utc("2026-11-16")
DECEMBER = utc("2026-12-13")


def allowed(t0):
    return JUNE <= t0 < NOVEMBER and not OMIT <= t0 < OMIT + 86400 or DECEMBER <= t0 < e.p.CUTOFF


def project(payload):
    launch, events, k = e._validated(payload)
    require(k == 60, "Projection expects a whole archived minute")
    owners = {launch["request_sender"]: 0}
    out = []
    for event in events:
        address = event["trader"]
        owner = owners.setdefault(address, len(owners))
        out.append(
            [
                event["age_seconds"],
                event["transaction_lt"],
                owner,
                ORIGINS.index((event["side"], event["origin"])),
                event["quote_nanoton"],
                event["jetton_raw"],
                event["circulating_supply_raw"],
                event["raised_funds_nanoton"],
                event["graduated"],
            ]
        )
    return {
        "jetton": launch["account"],
        "t0": launch["activation_utc"],
        "initial": launch["initial_buy_nanoton"],
        "parameters": launch["parameters"],
        "events": out,
    }


def restore(entry, age):
    """Filter on observed seconds before interpreting amounts or identities."""
    require(age in e.AGES, "Wrong reconstruction clock")
    launch = {
        "account": entry["jetton"],
        "activation_utc": entry["t0"],
        "request_sender": "R0",
        "initial_buy_nanoton": entry["initial"],
        "parameters": entry["parameters"],
    }
    events = []
    max_owner = 0
    for raw in entry["events"]:
        if raw[0] >= age:
            continue
        t, lt, owner, op, q, u, s, r, grad = raw
        require(
            op in (0, 1, 2) and 0 <= owner <= max_owner + 1 and type(grad) is bool,
            "Bad local trader order or operation",
        )
        max_owner = max(max_owner, owner)
        side, origin = ORIGINS[op]
        events.append(
            {
                "age_seconds": t,
                "transaction_lt": lt,
                "event_utc": entry["t0"] + t,
                "trader": f"R{owner}",
                "side": side,
                "origin": origin,
                "quote_nanoton": q,
                "jetton_raw": u,
                "circulating_supply_raw": s,
                "raised_funds_nanoton": r,
                "graduated": grad,
            }
        )
    return launch, events


def _compare(raw, projected):
    launch, events, _ = e._validated(raw)
    for k in e.AGES:
        compact, items = restore(projected, k)
        early = [event for event in events if event["age_seconds"] < k]
        require(len(items) == len(early), "Wrong trade cutoff")
        for timing in e.TIMINGS if k < 60 else ("relative",):
            x, ref, live = e.inputs(launch, early, k, timing)
            q, ref2, live2 = e.inputs(compact, items, k, timing)
            require(
                (ref, live) == (ref2, live2) and all(x[key] == q[key] for key in e.FULL),
                "Owner projection changed prefix features",
            )


def raw_minutes():
    """Requires only the pinned local launches/events tables; no API or network code."""
    spec = e.design()["inputs"]
    manifest = read(INPUTS / "index.json", spec["source_index"])
    rows = rd.archive()
    approved = {r["jetton"]: r["t0"] for r in rows}
    states = {s["jetton"]: s["source"] for s in e.p.curve.rows()}
    require(len(approved) == spec["n_archive"] and set(approved) == set(states), "Wrong base membership")
    for source, root in sp.ARCHIVES.items():
        doc = read(root / "manifest.json", manifest["sha256_sources"][source])
        for file in ("launches.jsonl", "events.jsonl"):
            require(digest(root / file) == doc["files"][file], "Different launch or trade table")
        launches = {}
        with (root / "launches.jsonl").open("rb") as stream:
            for launch in map(json.loads, stream):
                key = launch["account"]
                if key not in approved:
                    continue
                require(
                    key not in launches
                    and states[key] == source
                    and launch["activation_utc"] == approved[key]
                    and launch["covered_seconds"] >= 60
                    and allowed(approved[key]),
                    "Unapproved activation",
                )
                launches[key] = launch
        ledger = defaultdict(list)
        with (root / "events.jsonl").open("rb") as stream:
            for item in map(json.loads, stream):
                key = item["account"]
                if key not in launches:
                    continue
                age = item["event_utc"] - approved[key]
                require(age == item["age_seconds"] and age >= 0, "Inconsistent event clock")
                if age < 60:
                    ledger[key].append(item)
        for key, launch in launches.items():
            approved.pop(key)
            yield e.wire.make_prefix(launch, ledger[key], e.FACTORY)
    require(not approved, "Missing original minutes")


def projection():
    stamps = sha256()
    output = []
    for i, raw in enumerate(raw_minutes(), 1):
        minute = project(raw)
        _compare(raw, minute)
        stamps.update(encode(raw))
        output.append(minute)
        if i % 3000 == 0:
            print("Projected all k from", i, "minutes", flush=True)
    output.sort(key=lambda t: (t["t0"], t["jetton"]))
    blob = b"".join(map(encode, output))
    require(len(blob) <= MAX_RAW, "Oversized minute projection")
    return blob, {
        "plan": e.PLAN,
        "n": len(output),
        "events": sum(len(r["events"]) for r in output),
        "projection_sha256": sha256(blob).hexdigest(),
        "original_prefixes_sha256": stamps.hexdigest(),
        "event_columns": list(COLUMNS),
        "operation_order": [list(a) for a in ORIGINS],
    }


def build():
    require(
        not SEAL and not (e.BASE / FILE).exists() and not (e.BASE / "minutes.json").exists(),
        "Already projected",
    )
    blob, doc = projection()
    put(e.BASE / FILE, gzip.compress(blob, compresslevel=7, mtime=0))
    save(e.BASE / "minutes.json", doc)
    return digest(e.BASE / "minutes.json")


def minutes():
    require(SEAL, "Unsealed minute table")
    doc = read(e.BASE / "minutes.json", SEAL)
    require(
        doc["plan"] == e.PLAN
        and tuple(doc["event_columns"]) == COLUMNS
        and tuple(map(tuple, doc["operation_order"])) == ORIGINS,
        "Wrong compressed schema",
    )
    with gzip.open(e.BASE / FILE, "rb") as f:
        blob = f.read(MAX_RAW + 1)
    require(
        len(blob) <= MAX_RAW and sha256(blob).hexdigest() == doc["projection_sha256"],
        "Unmatched observations",
    )
    rows = [json.loads(line) for line in blob.splitlines()]
    require(
        len(rows) == len({r["jetton"] for r in rows}) == doc["n"] == 14329
        and sum(len(r["events"]) for r in rows) == doc["events"]
        and all(allowed(r["t0"]) for r in rows),
        "Wrong master, time or event count",
    )
    return rows


def verify_sources():
    blob, doc = projection()
    require(
        doc == read(e.BASE / "minutes.json", SEAL) and blob == b"".join(map(encode, minutes())),
        "Different archive projection",
    )
    return doc


def observations():
    spec = e.design()["inputs"]
    require(
        e.p.curve.TAPE_SHA == spec["curve_states"]
        and sp.PATH_SHA == spec["paths"]
        and rolling.PLAN == spec["calendar"],
        "Wrong underlying cohort",
    )
    full = rd.archive()
    states = {t["jetton"]: t for t in e.p.curve.rows()}
    paths = {t["jetton"]: t for t in sp.rows()}
    source = minutes()
    cases = []
    for x, minute in zip(sorted(full, key=lambda r: (r["t0"], r["jetton"])), source, strict=True):
        a = x["jetton"]
        require(a == minute["jetton"] and x["t0"] == minute["t0"], "Input clock or identity mismatch")
        case = ds.observation(x, states.pop(a), paths.pop(a), "v31")
        raw, live, _ = e.inputs(*restore(minute, 60), 60, "relative")
        require(
            x["eligible"] == live and all(raw[k] == x[k] for k in e.FULL),
            "Full-minute model inputs changed",
        )
        case["minute"] = minute
        cases.append(case)
    reference = read(REFERENCE / "fit.json", spec["base_fit"])
    selected = [r for r in cases if r["x"]["eligible"]]
    require(
        not states
        and not paths
        and len(selected) == spec["n_base"]
        and reference["plan"] == e.p.PLAN
        and reference["version"] == "current"
        and ds.signature(selected) == reference["data_sha256"],
        "Wrong original price population",
    )
    return cases, reference


def calendar(cases, reference):
    """Read the exact paired historical IDs and current-model scores. No age-k gate is applied here."""
    blob = gzip.decompress((REFERENCE / "predictions.csv.gz").read_bytes())
    require(sha256(blob).hexdigest() == reference["predictions_sha256"], "Changed original scores")
    reader = csv.reader(io.StringIO(blob.decode(), newline=""))
    header = next(reader)
    require(header == ["period", "jetton", "t0", *ds.DETAILS], "Changed target columns")
    columns = [header.index(k) for k in TARGETS]
    by_account = {row["x"]["jetton"]: i for i, row in enumerate(cases)}
    groups = []
    seen = set()
    for name, start, test in rd.folds([r["x"] for r in cases]):
        indices = [by_account[x["jetton"]] for x in test]
        require(
            len(indices) == len(set(indices)) and seen.isdisjoint(indices),
            "Duplicate validation activation",
        )
        seen.update(indices)
        held = []
        scores = []
        for i in indices:
            if cases[i]["x"]["eligible"]:
                row = next(reader)
                require(
                    row[0] == name and ds.identity(cases[i]) == (int(row[2]), row[1]),
                    "Changed test order",
                )
                scores.append([float(row[j]) for j in columns])
                held.append(i)
        groups.append((name, start, indices, held, scores))
    spec = e.design()["inputs"]
    require(
        not next(reader, None)
        and [g[0] for g in groups] == spec["periods"]
        and [len(g[3]) for g in groups] == spec["test_counts"],
        "Changed validation membership",
    )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--build", action="store_true")
    opts.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    if args.build:
        print(build())
    elif args.sources:
        print(encode(verify_sources()).decode(), end="")
    else:
        cases, reference = observations()
        print(
            [
                (name, len(all_rows), len(common))
                for name, _, all_rows, common, _ in calendar(cases, reference)
            ]
        )


if __name__ == "__main__":
    main()
