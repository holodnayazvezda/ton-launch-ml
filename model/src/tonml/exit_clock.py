"""Predeclared single-position exit clocks. Original and conditional payouts use separate archives."""

from __future__ import annotations

import argparse
import gzip
import json
from hashlib import sha256
from typing import NamedTuple

from . import exit_clock_engine as engine
from . import return_dist_grid_execution as dx
from . import return_dist_grid_payout as dpg
from .core import HOME, TON, digest, encode, put, read, require, save
from .price_assess import unzip

BASE = HOME / "exit_clock"
PLAN = "51871dcd72b79ce4b8b7cd8aba047b4c0cc2ba9f676c123a315c85b38ca58618"
SEAL = "7ed91a80cc2a86fe73e716ac19b22de0c2dce5998d25fd51d08d0b61a38afc8d"
LIMIT = 16_000_000
EXITS = engine.EXITS
PRIMARY = engine.PRIMARY
LAWS = ("ordinary", "payout")
BOOTSTRAP = {"block_days": 3, "draws": 2000, "seed": 281255, "alpha": 0.05}
g = engine.grid


class Record(NamedTuple):
    key: str
    t0: int
    entry_ranks: int
    ceiling_nt: int | None
    cells: tuple[g.Cell, ...]


def design():
    spec = read(BASE / "plan.json", PLAN)
    sources = {
        "orders": g.rb.TAPE_SHA,
        "states": g.surface.j.o.c.TAPE_SHA,
        "ordinary": engine.refined.SEAL,
        "conditional": engine.payout.SEAL,
        "means": dx.MEANS,
        "selection": dx.SEAL,
        "sensitivity": dpg.SEAL,
    }
    require(
        spec["schema"] == "ton-exit-clock-1"
        and spec["inputs"] == sources
        and spec["n"] == g.N
        and spec["held"] == dx.N
        and spec["clock"] == [g.rb.DECISION, g.rb.ENTRY]
        and tuple(spec["exits"]) == EXITS
        and spec["primary"] == PRIMARY
        and spec["reference"] == g.rb.EXIT
        and spec["stake"] == TON
        and spec["cap_bps"] == g.rb.CAP
        and spec["pair_cost"] == g.COST
        and spec["target_percent"] == 20
        and spec["bootstrap"] == BOOTSTRAP
        and spec["execution_allowed"] is spec["adaptive_exit"] is False,
        "Unsupported clock protocol",
    )
    return spec


def parse(raw, law):
    require(law in LAWS and len(raw) <= LIMIT, "Unexpected archive")
    rows = []
    previous = None
    seen = set()
    for line in raw.splitlines():
        asset, t0, entries, upper, items = json.loads(line)
        require(
            type(entries) is int
            and entries > 0
            and len(items) == len(EXITS)
            and asset not in seen
            and g.rb.allowed(t0)
            and (previous is None or previous < (t0, asset)),
            "Unrecognised activation, rank or date",
        )
        previous = t0, asset
        seen.add(asset)
        cells = tuple(g.Cell(*a) for a in items)
        first = cells[0]
        require(
            (first.allowed and type(upper) is int) or (not first.allowed and upper is None),
            "Bad ordinary-sale ceiling",
        )
        for q in cells:
            g.validate(q, TON)
            require(
                q.allowed == first.allowed and q[1:4] == first[1:4] and q.ranks % entries == 0,
                "Expiry influenced admission",
            )
            if law == "ordinary":
                require(
                    first.misses * q.ranks == q.misses * first.ranks,
                    "Exit rank changed the fraction of entry refusals",
                )
            if q.status in ("strict", "bounded") and q.low > 0:
                require(q.low <= upper, "Unreachable positive net lower endpoint")
        rows.append(Record(dx.A.checksum(asset), t0, entries, upper, cells))
    require(len(rows) == g.N, "Missing historical cases")
    return rows


def release():
    design()
    require(SEAL, "No exit-clock release")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and set(card["laws"]) == set(LAWS)
        and card["execution_allowed"] is card["adaptive_exit"] is False,
        "Wrong release identity",
    )
    return card


def dataset(law):
    require(law in LAWS, "Unrecognised scenario")
    meta = release()["laws"][law]
    p = BASE / (law + ".jsonl.gz")
    require(
        p.is_file() and not p.is_symlink() and digest(p) == meta["archive"], "Changed exit-clock archive"
    )
    raw = unzip(p, LIMIT)
    require(sha256(raw).hexdigest() == meta["raw"], "Changed exit-clock body")
    return raw


def rows(law="ordinary"):
    return parse(dataset(law), law)


def report(law="ordinary"):
    require(law in LAWS, "Unrecognised scenario")
    item = read(BASE / (law + ".json"), release()["laws"][law]["report"])
    require(
        item["law"] == law
        and item["plan"] == PLAN
        and item["conditional_only"] is (law == "payout")
        and item["execution_allowed"] is False,
        "Unexpected label definition",
    )
    return item


def publish(*, projected=None):
    from . import exit_clock_stats as stats

    design()
    require(not SEAL and not (BASE / "seal.json").exists(), "Exit-clock labels are frozen")
    tables, checks = projected if projected is not None else engine.compute(progress=True)
    metadata = {}
    docs = {}
    for law in LAWS:
        raw = tables[law]
        docs[law] = stats.summary(parse(raw, law), law, checks[law])
    stats.compare(parse(tables["ordinary"], "ordinary"), parse(tables["payout"], "payout"))
    for law in LAWS:
        raw = tables[law]
        body = gzip.compress(raw, compresslevel=5, mtime=0)
        put(BASE / (law + ".jsonl.gz"), body)
        file = BASE / (law + ".json")
        save(file, docs[law])
        metadata[law] = {
            "archive": sha256(body).hexdigest(),
            "raw": sha256(raw).hexdigest(),
            "report": digest(file),
        }
    save(
        BASE / "seal.json",
        {"plan": PLAN, "laws": metadata, "execution_allowed": False, "adaptive_exit": False},
    )
    print("SHA-256", digest(BASE / "seal.json"))
    return docs


def verify(*, sources=False):
    from . import exit_clock_stats as stats

    design()
    cases = {key: rows(key) for key in LAWS}
    stats.compare(cases["ordinary"], cases["payout"])
    if sources:
        frozen, checks = engine.compute()
        for law in LAWS:
            require(
                frozen[law] == dataset(law) and checks[law] == report(law)["checks"],
                "Rebuilt clocks differ",
            )
    for law in LAWS:
        doc = report(law)
        require(doc == stats.summary(cases[law], law, doc["checks"]), "Changed exit-clock statistics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", choices=LAWS, default="ordinary")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--sources", action="store_true")
    parser.add_argument(
        "--part",
        choices=(
            "all",
            "held",
            "december",
            "half",
            "half_fixed",
            "half_one",
            "donor",
            "donor_fixed",
            "donor_one",
        ),
        default="held",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.sources or args.verify:
        verify(sources=args.sources)
    doc = report(args.law)
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        from . import exit_clock_stats as stats

        stats.show(doc, args.part)


if __name__ == "__main__":
    main()
