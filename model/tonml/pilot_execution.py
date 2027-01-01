"""Audit already selected TON watch signals. No wallet access, fitting or new policy selection."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter
from hashlib import sha256
from itertools import product

from . import price_joint as joint
from . import scenario_curve as c
from . import sizes
from .core import HOME, TON, encode, read, require, utc
from .mixture_data import NAMES

OUT = HOME / "pilot_execution"
PLAN = "d21403b2c114055859c90fc40acbef4aeb7cd13041895a02df5c10b24cbde70f"
LOCK = "2bc614d78418fe219b6b32d70d94d801088453b9cf8d1c5c4e8d65b195714824"
TAPE = OUT / "requests.jsonl.gz"
METHODS = ("forest", "network", "blend", "stack")
ENTRIES = (65, 70, 75)
EXITS = (245, 250, 255)
ROUND_TRIP = (0, c.COST, 10_000_000, 25_000_000, 50_000_000)
PER_MISS = (0, c.COST, 25_000_000)
CAP = 500
LIMIT = 16_000_000
CLOCKS = tuple(product(ENTRIES, EXITS))
PERIODS = ("early4", *NAMES[4:])
NOMINAL = CLOCKS[0]


def design():
    spec = read(OUT / "plan.json", PLAN)
    d = spec["inputs"]
    require(
        (d["price_joint_plan"], d["price_joint_fit"], d["price_joint_seal"], d["states"], d["sizes"])
        == (joint.PLAN, joint.FIT, joint.SEAL, c.TAPE_SHA, sizes.LABELS_SHA)
        and (spec["primary"], *spec["diagnostics"]) == METHODS
        and set(METHODS) == set(joint.WEIGHT)
        and spec["policy"] == "watch"
        and spec["execution_allowed"] is False
        and spec["stake_nt"] == TON
        and spec["cap_bps"] == CAP == joint.o.CAPS[joint.MAIN]
        and (spec["decision_age_s"], spec["entry_age_s"], spec["exit_age_s"]) == (c.DECISION, *NOMINAL)
        and spec["base_cost_nt"] == c.COST
        and tuple(spec["timing"]["entry_ages"]) == ENTRIES
        and tuple(spec["timing"]["exit_ages"]) == EXITS
        and tuple(spec["costs"]["round_trip_nt"]) == ROUND_TRIP
        and tuple(spec["costs"]["per_miss_nt"]) == PER_MISS
        and joint.release()[1]["selected"] == METHODS[0],
        "Unknown execution audit",
    )
    return spec


def reserve(rows, exit_age):
    """Fixed order. Every attempt reserves the slot including cap misses and unknown outcomes."""
    free = 0
    kept = []
    for r in rows:
        if r["t0"] + 60 >= free:
            kept.append(r)
            free = r["t0"] + exit_age
    return kept


def approved(t0):
    return utc("2026-07-11") <= t0 and (
        t0 + max(EXITS) < utc("2026-11-28")
        or utc("2026-12-13") <= t0
        and t0 + max(EXITS) < utc("2026-12-28")
    )


def select():
    """Regenerate each watch decision from sealed out-of-time probabilities and local support."""
    from . import price_joint_verify

    design()
    return watch(price_joint_verify.records(), METHODS, archived())


def archived():
    return {tag: joint.report()["policies"][tag]["watch"] for tag in METHODS}


def watch(rows, methods, published):
    from . import price_joint_assess as assess

    require(
        len(rows) == 9886
        and len({r["jetton"] for r in rows}) == 9886
        and rows == sorted(rows, key=lambda r: (r["t0"], r["jetton"])),
        "Unordered watch candidates",
    )
    by_key = {}
    for tag in methods:
        accepted = [r for r in rows if not assess.reasons(r, tag)]
        kept = reserve(accepted, c.EXIT)
        expected = published[tag]
        require(
            assess.simulate(rows, tag, "watch") == expected
            and expected["signals"] == sha256(encode([r["jetton"] for r in kept])).hexdigest(),
            "Changed watch policy or selected keys",
        )
        for r in kept:
            a = r["jetton"]
            require(approved(r["t0"]) and r["period"] in NAMES, "Signal outside original scope")
            item = by_key.setdefault(
                a,
                dict(
                    jetton=a,
                    t0=r["t0"],
                    period=r["period"],
                    sender=r["sender"],
                    mark=r["net"],
                    cap=r["band"] <= joint.MAIN,
                    methods=[],
                ),
            )
            item["methods"].append(tag)
    return sorted(by_key.values(), key=lambda r: (r["t0"], r["jetton"]))


def references(signals, methods=METHODS, published=None):
    """Bind the audit to independently sealed marks, delayed-state inputs and strict outcomes."""
    keys = {r["jetton"] for r in signals}
    states = {r["jetton"]: r for r in c.rows() if r["jetton"] in keys}
    old = {r["jetton"]: r for r in sizes.load_rows(size_nanoton=TON) if r["jetton"] in keys}
    require(len(keys) == len(signals) == len(states) == len(old) > 0, "Missing execution inputs")
    published = archived() if published is None else published
    for tag in methods:
        kept = [r for r in signals if tag in r["methods"]]
        require(
            published[tag]["signals"] == sha256(encode([r["jetton"] for r in kept])).hexdigest(),
            "Missing, added or reordered watch keys",
        )
    for r in signals:
        a = r["jetton"]
        s, x = states[a], old[a]
        require(
            approved(r["t0"])
            and r["t0"] == s["t0"] == x["t0"]
            and r["period"] in NAMES
            and r["methods"] == [tag for tag in methods if tag in r["methods"]]
            and r["methods"]
            and c.net(s, TON) == x["net_main"] == r["mark"]
            and (joint.observation(s)["band"] <= joint.MAIN) is r["cap"],
            "Changed watch outcome or identity",
        )
    return states, old


MECHANISM = "a33f07247d3d44b835fcce9634bddbed8cf82571682e350de9aef8fe800c8a73"


def extra():
    spec = read(OUT / "mechanism.json", MECHANISM)
    require(spec["base"] == PLAN and spec["execution_allowed"] is False, "Unknown mechanism diagnostic")
    return spec


def body(rows):
    return b"".join(encode(r) for r in rows)


ENCLOSURE = "0aba1bb24803970c4bba36e1437a94883b329f02f753c50f020be568c3e519cf"
PINS = {
    "joint": "399a8cd3e66118343733a53fb2f354821c0899874a1204c07bae90868faee89a",
    "experts": "d5a9fff29ff5d84e2cf4341c8bdf07206728010da056d1520b68ecc79047cc92",
}


def unpack(path, pin):
    require(not path.is_symlink() and 0 < path.stat().st_size <= LIMIT, "Bad request archive")
    with gzip.open(path, "rb") as f:
        raw = f.read(LIMIT + 1)
    require(len(raw) <= LIMIT and sha256(raw).hexdigest() == pin, "Changed pilot requests")
    return [json.loads(v) for v in raw.splitlines()]


def as_csv(lines):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=tuple(lines[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(lines)
    return buf.getvalue().encode()


def compute(*, sources=False):
    from . import pilot_execution_assess as study
    from . import pilot_execution_experts as ex
    from .pilot_execution_replay import Case

    design()
    extra()
    ex.design()
    spec = read(OUT / "enclosure.json", ENCLOSURE)
    require(
        (spec["base"], spec["mechanism"], spec["experts"]) == (PLAN, MECHANISM, ex.PLAN)
        and spec["execution_allowed"] is False,
        "Wrong enclosure plan",
    )
    variants = [
        ("joint", TAPE, METHODS, archived(), select),
        ("experts", ex.TAPE, ex.METHODS, ex.archived(), ex.select),
    ]
    summary, meta, memo = {}, {}, {}
    lines = []
    for key, path, methods, published, redo in variants:
        rows = unpack(path, PINS[key])
        signals = [r["signal"] for r in rows]
        if sources:
            from .pilot_execution_source import reconstruct

            require(redo() == signals, "Selected keys differ from regenerated forecasts")
            require(
                body(reconstruct(signals, methods, published)) == body(rows), "Different raw requests"
            )
        states, old = references(signals, methods, published)
        cache = []
        for r in rows:
            a = r["signal"]["jetton"]
            common = {**r, "signal": {k: v for k, v in r["signal"].items() if k != "methods"}}
            witness = sha256(encode(common)).hexdigest()
            require(memo.setdefault(a, witness) == witness, "Cross-study request discrepancy")
            cache.append(study.evidence(Case(r, states[a], old[a])))
        meta[key] = dict(
            keys=len(signals),
            calls=sum(len(r["calls"]) for r in rows),
            tail=sum(len(r["unverified"]) for r in rows),
            unsupported=sum(bool(r["error"]) for r in rows),
            oracle_checks=sum(len(r["oracle"]) for r in rows),
            sources=dict(Counter(s["source"] for s in states.values())),
        )
        for name in methods:
            group = [r for r in cache if name in r["signal"]["methods"]]
            result = study.assess(group, published[name])
            if name in summary:
                require(result == summary[name], "Control methods changed")
            else:
                summary[name] = result
                lines.extend(study.table_row(r, name) for r in group)
    doc = dict(
        plan=PLAN,
        mechanism=MECHANISM,
        experts=ex.PLAN,
        enclosure=ENCLOSURE,
        tapes=PINS,
        unique_keys=len(memo),
        evidence=meta,
        methods=summary,
        execution_allowed=False,
    )
    return doc, as_csv(lines)


def report():
    require(LOCK, "Unsealed pilot")
    seal = read(OUT / "seal.json", LOCK)
    require(seal["execution_allowed"] is False and seal["plan"] == PLAN, "Unknown pilot seal")
    return read(OUT / "report.json", seal["report"])


def verify(*, sources=False):
    doc = report()
    fresh, signals = compute(sources=sources)
    require(
        fresh == doc
        and sha256(signals).hexdigest() == read(OUT / "seal.json", LOCK)["signals"]
        and (OUT / "signals.csv").read_bytes() == signals,
        "Changed pilot results",
    )
    return doc


def show(doc):
    print("Fixed watch audit • 1 TON • +5% cap • amounts in TON • conditional, no orders")
    print("method        quotes    mark      known   miss    open  replay-known")
    for t in ("forest", "network", "blend", "stack", "experts", "experience", "vote", "hard"):
        r = doc["methods"][t]
        s = r["strict"]
        amount = "n/a" if s["known_nt"] is None else f"{s['known_nt'] / TON:+.6f}"
        print(
            f"{t:12} {s['n']:6} {r['static']['known_nt'] / TON:+10.6f} {s['known']:7} {s['miss']:6} {s['unknown']:7} {amount:>13}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        action="store_true",
        help="Rebuild decisions and witnesses from local historical archives",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = verify(sources=args.sources)
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        show(doc)


if __name__ == "__main__":
    main()
