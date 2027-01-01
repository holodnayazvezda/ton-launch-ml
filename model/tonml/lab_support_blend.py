"""Reduce the effect of earlier contract generations as modern labels mature."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
from hashlib import sha256
from pathlib import Path

from . import lab_legacy_transfer as transfer
from . import trigger_calibration as c
from . import trigger_calibration_assess as qa
from .core import HOME, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_support_blend"
PLAN = "0a1541a9d8c6297f9fadb056c746b8f5cf94095537b45d0e5864b6fc6e3d63d3"
SOURCE = "7b108ff11ffe9a52eacf4ad98ce542537952bbb6a0fd7bf46ebf98a525d28dc1"
CANDIDATES = ("support_blend", "fixed_quarter")
TAGS = (c.REF, *CANDIDATES)


def weights(fit):
    a, b = (fit["heads"][name] for name in ("transfer_index", "transfer_storage"))
    require(
        a["modern_hits"] == b["modern_hits"]
        and min(a["legacy_hits"], b["legacy_hits"], a["modern_hits"]) >= 0,
        "Mismatched confirmed support",
    )
    legacy = 0.25 * min(a["legacy_hits"], b["legacy_hits"])
    total = legacy + a["modern_hits"]
    return dict(support_blend=0.5 * legacy / total if total else 0.0, fixed_quarter=0.25)


def rates(p, borrowed, w, blocked):
    require(set(w) == set(CANDIDATES) and all(0 <= ch <= 0.5 for ch in w.values()), "Invalid mixture")
    if blocked:
        require(p[2] == borrowed == 0, "Physical block calibration changed")
        return {name: p for name in CANDIDATES}
    return {name: c.with_hit(p, p[2] * (1 - weight) + borrowed * weight) for name, weight in w.items()}


def evaluate():
    plan = read(BASE / "plan.json", PLAN)
    require(
        plan["baseline"] == c.base.SEAL
        and plan["transfer"] == SOURCE
        and tuple(plan["candidates"]) == CANDIDATES
        and plan["execution_allowed"] is False,
        "Wrong ensemble protocol",
    )
    source = read(transfer.BASE / "seal.json", SOURCE)
    fits = read(transfer.BASE / "fits.json", source["fits"])
    raw = unzip(transfer.BASE / "scores.csv.gz", 15_000_000)
    require(sha256(raw).hexdigest() == source["scores"], "Unexpected transfer forecasts")
    archive = list(csv.DictReader(io.StringIO(raw.decode())))
    by = {p["key"]: p for p in archive}
    output = []
    require(len(by) == len(archive) == 9886, "Invalid scored joins")
    for x in qa.archive():
        item = by.pop(x.key)
        fit = fits[x.period]
        require(
            int(item["t0"]) == x.time
            and item["period"] == x.period
            and int(item["cutoff"]) == fit["cutoff"] <= x.time
            and int(item["latest_available"]) == fit["latest"]
            and fit["latest"] <= fit["cutoff"]
            and float(item["tree_up20_low"]) == x.rates[2]
            and int(item["observed"]) == x.actual[2],
            "Wrong temporal support",
        )
        borrowed = (
            float(item["transfer_index_up20_low"]) + float(item["transfer_storage_up20_low"])
        ) / 2
        pred = rates(x.rates, borrowed, weights(fit), x.blocked)
        output.append(
            (x, {c.REF: x.rates, **pred}, dict(cutoff=fit["cutoff"], latest_available=fit["latest"]))
        )
    require(not by, "Some forecasts were omitted")
    doc = qa.evaluate(output, tags=TAGS, plan=PLAN)
    doc["legacy_weight"] = {tag: weights(fit) for tag, fit in fits.items()}
    return doc, qa.log_bytes(output, tags=TAGS)


def deliver(root=BASE, *, build=False):
    doc, raw = evaluate()
    seal = dict(
        plan=PLAN,
        baseline=c.base.SEAL,
        source=SOURCE,
        execution_allowed=False,
        report=sha256(encode(doc, pretty=True)).hexdigest(),
        scores=sha256(raw).hexdigest(),
    )
    if build:
        root.mkdir(parents=True, exist_ok=True)
        for key, data in (
            ("report.json", encode(doc, pretty=True)),
            ("seal.json", encode(seal, pretty=True)),
            ("scores.csv.gz", gzip.compress(raw, compresslevel=5, mtime=0)),
        ):
            with (root / key).open("xb") as out:
                out.write(data)
    require(
        read(root / "seal.json") == seal
        and read(root / "report.json", seal["report"]) == doc
        and unzip(root / "scores.csv.gz", 15_000_000) == raw,
        "Benchmark changed",
    )
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=BASE)
    cli.add_argument("--build", action="store_true")
    args = cli.parse_args()
    res = deliver(args.out, build=args.build)
    qa.show(res)
    print("Доля Legacy", res["legacy_weight"])
