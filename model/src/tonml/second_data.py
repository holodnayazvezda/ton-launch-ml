"""An address-free, per-launch trade tape with second-level clocks for offline learning.

Master keys are for joins only. Integer participant codes cannot link across launches.
No outcome fields are stored here. Rebuilding the tape reads only local TON archives.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256

from . import domain, legacy_data, price_data
from . import scenario_path as sp
from .core import HOME, TON, digest, encode, put, read, require, save
from .market import FULL, market_features

BASE = HOME / "seconds"
PLAN = "63b8f0a1f4920f272215650be8e9af5626a4dd2efd756acf7c29180549e838b0"
SEAL = "831e7da2e17b66fc84d12157b7a42ed3a12014a90f3b35e9d096df6ab13ed6fd"
FILE = BASE / "minutes.jsonl.gz"
SAFE = 16_000_000


def design():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["domain"] == domain.SEAL
        and doc["schema"] == "ton-seconds-1"
        and doc["legacy"] == legacy_data.INDEXES
        and not doc["execution_allowed"]
        and doc["index"] == sp._plan()["index_sha256"],
        "Incompatible trade tape plan",
    )
    return doc


def ticks(launch, flow):
    owners = {launch["request_sender"].upper(): 0}
    out = []
    prev_age, prev_lt = -1, -1
    seen = set()
    for e in flow:
        age = e["age_seconds"]
        lt = e["transaction_lt"]
        q = e["quote_nanoton"]
        key = e["transaction_hash"]
        require(
            type(age) is int
            and 0 <= age < 60
            and prev_age <= age
            and type(lt) is int
            and lt > prev_lt
            and key not in seen
            and e["side"] in ("buy", "sell")
            and type(q) is int
            and q > 0,
            "Unordered, repeated or late trade in minute tape",
        )
        seen.add(key)
        alias = owners.setdefault(e["trader"].upper(), len(owners))
        out.append([age, q if e["side"] == "buy" else -q, alias])
        prev_age, prev_lt = age, lt
    return out


def check(tape, x):
    prev = -1
    greatest = 0
    bought = Counter()
    sold = Counter()
    times = set()
    orders = 0
    for t, q, who in tape:
        require(
            type(t) is type(q) is type(who) is int
            and 0 <= t < 60
            and t >= prev
            and q != 0
            and 0 <= who <= greatest + 1,
            "Bad trade id or clock",
        )
        prev = t
        greatest = max(greatest, who)
        times.add(t)
        if q > 0:
            orders += 1
            bought[who] += q
        else:
            sold[who] -= q
    require(
        len(tape) == x["trades"]
        and len(times) == x["active_seconds"]
        and orders == x["buys"]
        and len(tape) - orders == x["sells"]
        and len(bought) == x["buyers"]
        and len(sold) == x["sellers"]
        and sum(bought.values()) / TON == x["buy_ton"]
        and sum(sold.values()) / TON == x["sell_ton"]
        and sold[0] / TON == x["requester_sales_ton"],
        "Minute tape disagrees with locked features",
    )


def primary():
    meta = read(HOME / "marks_v2/tables/index.json", design()["index"])["sha256_sources"]
    for source, root in sp.ARCHIVES.items():
        doc = read(root / "manifest.json", meta[source])
        for file in ("launches.jsonl", "events.jsonl"):
            require(digest(root / file) == doc["files"][file], "Different input file")
        events = defaultdict(list)
        with (root / "events.jsonl").open("rb") as f:
            for e in map(json.loads, f):
                if e["age_seconds"] < 60:
                    events[e["account"]].append(e)
        with (root / "launches.jsonl").open("rb") as f:
            for launch in map(json.loads, f):
                yield "v31", launch, events.pop(launch["account"], [])
        require(not events, "Unpaired first minute events")


def earlier():
    from .legacy_market import market, markets

    for v in legacy_data.VERSIONS:
        for args in markets(v):
            if not args[3]:
                continue
            launch, events, _ = market(v, *args)
            if launch is not None and legacy_data.initial_supported(launch, events):
                yield v, launch, [e for e in events if e["age_seconds"] < 60]


def reconstruct(dataset):
    expected = {obs["x"]["jetton"]: obs for obs in dataset}
    records = {}
    for source in (primary, earlier):
        for v, launch, flow in source():
            a = launch["account"]
            if a not in expected:
                continue
            obs = expected[a]
            x = obs["x"]
            require(
                v == obs["domain"]
                and a not in records
                and x["t0"] == launch["activation_utc"]
                and all(
                    e["account"] == a and e["event_utc"] == x["t0"] + e["age_seconds"] for e in flow
                ),
                "Repeated or mislabeled prefix",
            )
            fresh = market_features(launch, flow)
            for k in FULL:
                require(
                    math.isclose(x[k], fresh[k], rel_tol=1.0e-12, abs_tol=1.0e-12),
                    f"Minute mismatch {k} in {a}",
                )
            seq = ticks(launch, flow)
            check(seq, x)
            records[a] = seq
    require(records.keys() == expected.keys(), "Unmatched eligible first minutes")
    return [[a, x["x"]["t0"], x["domain"], records[a]] for a, x in expected.items()]


def summarize(dataset, records):
    seen = set()
    stats = defaultdict(Counter)
    signals = sha256()
    for obs, (a, t, v, seq) in zip(dataset, records, strict=True):
        x = obs["x"]
        require(
            a == x["jetton"] and a not in seen and t == x["t0"] and v == obs["domain"],
            "Unaligned launch identity",
        )
        seen.add(a)
        check(seq, x)
        signals.update(encode([a, t, [x[k] for k in FULL]]))
        group = stats[v]
        group["n"] += 1
        group["trades"] += len(seq)
        group["idle"] += not seq
        group["at_least_5"] += len(seq) >= 5
        group["occupied_seconds"] += len({t for t, q, i in seq})
        group["last_10_seconds"] += sum(t >= 50 for t, q, i in seq)
    require(
        len(seen) == 22923 and stats["v31"]["n"] == 14315 and set(stats) == {"v31", *domain.LEGACY},
        "Unexpected training population",
    )
    return dict(
        n=len(seen),
        groups={k: dict(v) for k, v in stats.items()},
        trades=sum(v["trades"] for v in stats.values()),
        input_sha256=signals.hexdigest(),
        features=len(FULL),
        execution_allowed=False,
    )


def build():
    design()
    require(not SEAL and not (BASE / "seal.json").exists(), "Trade tape already frozen")
    dataset = price_data.load("plus_all")
    records = reconstruct(dataset)
    report = summarize(dataset, records)
    raw = b"".join(map(encode, records))
    require(len(raw) <= SAFE, "Tape size exceeded")
    put(FILE, gzip.compress(raw, compresslevel=5, mtime=0))
    save(
        BASE / "seal.json",
        dict(plan=PLAN, report=report, raw_sha256=sha256(raw).hexdigest(), archive_sha256=digest(FILE)),
    )
    return digest(BASE / "seal.json")


def load(*, sources=False):
    design()
    require(SEAL, "Trade tape pending")
    seal = read(BASE / "seal.json", SEAL)
    require(seal["plan"] == PLAN and digest(FILE) == seal["archive_sha256"], "Changed tape source")
    with gzip.open(FILE, "rb") as f:
        raw = f.read(SAFE + 1)
    require(len(raw) <= SAFE and sha256(raw).hexdigest() == seal["raw_sha256"], "Modified tape")
    rows = [json.loads(line) for line in raw.splitlines()]
    dataset = price_data.load("plus_all")
    report = summarize(dataset, rows)
    require(report == seal["report"], "Different trade inventory")
    if sources:
        require(rows == reconstruct(dataset), "Different raw histories")
    return report, rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--sources", action="store_true")
    args = cli.parse_args()
    print(build() if args.build else load(sources=args.sources)[0])
