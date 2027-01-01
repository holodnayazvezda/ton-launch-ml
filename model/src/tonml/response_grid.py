"""Counterfactual response labels for each TON stake and each price limit.

Recalculate the same historical orders. Multiple within-second ranks are
possibilities, not mutually independent training rows or extra observations.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from . import response_bounds as rb
from . import surface as surface
from .core import HOME, TON, digest, put, read, require, save
from .price_assess import unzip

BASE = HOME / "response_grid"
PLAN = "dc56347c22aa3f14b3154598eb56691245100af70bc529a0b14144c60b1c7c2f"
SEAL = "6658fdd85de7396c75474a6a7a261f115852667ae1648aaf3ef668c3b07f115a"
SIZES = surface.SIZES
CAPS = surface.CAPS
COST = surface.COST
STATUS = ("unavailable", "miss", "strict", "bounded", "unknown")
THRESHOLDS = (-20, 0, 20, 100, 300)
N = 14329
LIMIT = 90_000_000


class Cell(NamedTuple):
    status: str
    min_out: int | None
    visible: bool
    blocked: bool | None
    ranks: int
    misses: int
    open_ranks: int
    low: int | None
    high: int | None

    @property
    def allowed(self):
        return self.status != "unavailable"


def design():
    from . import sizes

    spec = read(BASE / "plan.json", PLAN)
    expected = dict(
        bounds=rb.SEAL,
        orders=rb.TAPE_SHA,
        anchor=rb.LABELS_SHA,
        strict=sizes.LABELS_SHA,
        curve=surface.j.o.c.TAPE_SHA,
        surface=surface.SEAL,
    )
    require(
        spec["n"] == rb.N == N
        and all(spec["sources"][k] == v for k, v in expected.items())
        and spec["clocks"] == [60, 65, 245]
        and tuple(spec["amounts"]) == SIZES
        and tuple(spec["limits"]) == CAPS
        and spec["cost"] == COST == rb.COST
        and spec["execution_allowed"] is False,
        "Wrong response sample, fees or observations",
    )
    return spec


def validate(q, z):
    require(
        type(z) is int
        and z in SIZES
        and q.status in STATUS
        and type(q.visible) is bool
        and type(q.ranks) is type(q.misses) is type(q.open_ranks) is int
        and q.ranks > 0
        and 0 <= q.misses <= q.ranks
        and 0 <= q.open_ranks <= q.ranks - q.misses,
        "Invalid rank cells",
    )
    if not q.allowed:
        require(
            q.min_out is None
            and q.visible is False
            and q.blocked is None
            and q.misses == 0
            and q.open_ranks == q.ranks
            and q.low is q.high is None,
            "Unpriced amount",
        )
        return
    require(
        type(q.min_out) is int
        and q.min_out > 0
        and type(q.blocked) is bool
        and not (q.visible and q.blocked)
        and (not q.blocked or q.status in ("unknown", "miss")),
        "Impossible price",
    )
    if q.status == "unknown":
        require(q.open_ranks > 0 and q.low is q.high is None, "Unbounded history has no finite cash")
        return
    require(
        q.open_ranks == 0
        and type(q.low) is type(q.high) is int
        and -z - COST <= q.low <= q.high
        and (not q.misses or q.low <= 0 <= q.high),
        "Invalid conditional net interval",
    )
    if q.status == "miss":
        require(q.misses == q.ranks and q.low == q.high == 0, "Invalid refusal")
    elif q.status == "strict":
        require(q.ranks == 1 and not q.misses and q.low == q.high, "No unique rank")
    else:
        require(q.misses < q.ranks, "All ranks missed")


def check_row(cells):
    require(
        len(cells) == len(SIZES) * len(CAPS) and len({c.ranks for c in cells}) == 1,
        "Incomplete response grid",
    )
    for pos, z in enumerate(SIZES):
        block = cells[3 * pos : 3 * pos + 3]
        require(len({q.allowed for q in block}) == 1, "Eligibility depends on a price query")
        for q in block:
            validate(q, z)
        if block[0].allowed:
            for a, b in zip(block, block[1:]):
                require(
                    a.min_out >= b.min_out
                    and a.misses >= b.misses
                    and a.visible <= b.visible
                    and a.blocked >= b.blocked
                    and a.open_ranks <= b.open_ranks,
                    "Nonmonotone response under looser limit",
                )


def interval(q, z, k):
    require(k in THRESHOLDS and q.allowed, "Undefined event")
    if q.status == "unknown":
        return 0, 1
    if k == 0:
        return int(q.low > 0), int(q.high > 0)
    if k < 0:
        return int(100 * q.high <= z * k), int(100 * q.low <= z * k)
    return int(100 * q.low >= z * k), int(100 * q.high >= z * k)


def held():
    folder, meta = surface.release()
    chart = unzip(folder / "scores.csv.gz", 30_000_000)
    require(sha256(chart).hexdigest() == meta["records"], "Different historical holds")
    roster = {}
    for i, r in enumerate(csv.DictReader(io.StringIO(chart.decode()))):
        key = r["master_sha256"]
        require(key not in roster and int(r["cutoff"]) <= int(r["t0"]), "Repeated or leaked hold")
        roster[key] = (int(r["t0"]), r["period"])
    require(len(roster) == 9886, "Different evaluation population")
    return roster


def census(records):
    roster = held()
    groups = {
        k: {f"{z}_{b}": Counter() for z in SIZES for b in CAPS} for k in ("all", "held", "december")
    }
    for a, t, items in records:
        member = roster.pop(sha256(a.encode()).hexdigest(), None)
        keys = ["all"]
        if member is not None:
            require(member[0] == t, "Mismatched hold clock")
            keys.append("held")
            if member[1].startswith("dec"):
                keys.append("december")
        for j, q in enumerate(items):
            z, b = SIZES[j // 3], CAPS[j % 3]
            v = {"n": 1, q.status: 1}
            if q.allowed:
                v.update(
                    eligible=1,
                    visible=int(q.visible),
                    blocked=int(q.blocked),
                    mixed=int(q.status == "bounded" and q.misses > 0),
                )
                for k in THRESHOLDS:
                    lo, hi = interval(q, z, k)
                    v["low_" + str(k)] = lo
                    v["high_" + str(k)] = hi
            for key in keys:
                groups[key][f"{z}_{b}"].update(v)
    require(not roster, "Rows omitted from assessment")
    mandatory = (
        "n",
        "eligible",
        "visible",
        "blocked",
        "mixed",
        *STATUS,
        *(p + str(k) for p in ("low_", "high_") for k in THRESHOLDS),
    )
    for group, n in zip(groups.values(), (N, 9886, 1022), strict=True):
        for key, d in group.items():
            require(
                d["n"] == sum(d[k] for k in STATUS) == n and d["eligible"] + d["unavailable"] == n,
                "Missing response counts",
            )
            group[key] = {k: d[k] for k in mandatory}
    return groups


def payload(raw):
    require(len(raw) <= LIMIT, "Grid exceeds bounded format")
    prev = None
    seen = set()
    for line in raw.splitlines():
        a, t, values = json.loads(line)
        require(
            type(t) is int and rb.allowed(t) and a not in seen and (prev is None or prev < (t, a)),
            "Unordered, repeated or late launch",
        )
        cells = tuple(Cell(*v) for v in values)
        check_row(cells)
        prev = (t, a)
        seen.add(a)
        yield a, t, cells
    require(len(seen) == N, "Truncated outcome table")


def summary(raw, checks):
    return dict(plan=PLAN, n=N, execution_allowed=False, checks=checks, by=census(payload(raw)))


def release(root=BASE):
    design()
    root = Path(root).resolve()
    require(root != BASE or SEAL, "Unpublished response grid")
    meta = read(root / "seal.json", SEAL if root == BASE else None)
    require(
        meta["plan"] == PLAN
        and meta["n"] == N
        and not meta["execution_allowed"]
        and meta["fields"] == list(Cell._fields),
        "Wrong grid release",
    )
    return meta


def dataset(root=BASE):
    meta = release(root)
    path = Path(root) / "labels.jsonl.gz"
    require(
        path.is_file() and not path.is_symlink() and digest(path) == meta["archive"],
        "Grid digest mismatch",
    )
    raw = unzip(path, LIMIT)
    require(sha256(raw).hexdigest() == meta["raw"], "Wrong label grid")
    return raw


def rows():
    yield from payload(dataset())


def report():
    return read(BASE / "report.json", release()["report"])


def verify(root=BASE, *, sources=False):
    data = dataset(root)
    doc = read(Path(root) / "report.json", release(root)["report"])
    if sources:
        from . import response_grid_replay as replay

        original, checks = replay.compute()
        require(original == data and checks == doc["checks"], "Different historical orders or replay")
    require(doc == summary(data, doc["checks"]), "Response distribution changed")
    return doc


def build(root=BASE):
    from . import response_grid_replay as replay

    root = Path(root).resolve()
    require(not (root / "seal.json").exists() and (root != BASE or not SEAL), "Existing response grid")
    design()
    raw, checks = replay.compute()
    doc = summary(raw, checks)
    body = gzip.compress(raw, compresslevel=5, mtime=0)
    put(root / "labels.jsonl.gz", body)
    save(root / "report.json", doc)
    index = dict(
        plan=PLAN,
        n=N,
        fields=list(Cell._fields),
        execution_allowed=False,
        report=digest(root / "report.json"),
        archive=sha256(body).hexdigest(),
        raw=sha256(raw).hexdigest(),
    )
    save(root / "seal.json", index)
    print("SHA-256", digest(root / "seal.json"))
    return doc


def show(doc, part="held"):
    print("Только TON · пересчёт с учётом условий других заявок · без исполнения")
    print("  TON  Лимит   Всего  Один исход  Диапазон  Пропуск  Неизвестно   Плюс от 20%")
    for z in SIZES:
        for b in CAPS:
            r = doc["by"][part][f"{z}_{b}"]
            print(
                f"{z / TON:5g} {b / 100:+5g}% {r['eligible']:7} {r['strict']:10} {r['bounded']:9} {r['miss']:8} {r['unknown']:11}  {r['low_20']:4} … {r['high_20']:4}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--sources", action="store_true")
    parser.add_argument("--part", choices=("all", "held", "december"), default="held")
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    require(
        args.out == BASE or args.build or args.verify or args.sources,
        "Provide a comparison mode for custom data",
    )
    doc = (
        build(args.out)
        if args.build
        else verify(args.out, sources=args.sources)
        if args.verify or args.sources
        else report()
    )
    show(doc, args.part)


if __name__ == "__main__":
    main()
