"""Follow-up risk ranking on a shared eligibility pool, preserving the original benchmark."""

from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
from pathlib import Path

from . import lab_policy as base
from .core import digest, encode, read, require
from .price_assess import unzip

BASE = base.BASE / "common"
PLAN = "edd6b8c759b1563f71fee533dc42aaa9551698c99ebb1814583bfb744eb02a0e"


def design():
    doc = read(base.BASE / "plan_common.json", PLAN)
    require(
        doc["schema"] == "ton-lab-policy-common-support-1"
        and doc["model_sha256"] == base.trigger.SEAL
        and doc["execution_allowed"] is False
        and doc["conditional_only"] is True
        and doc["earlier_study"] == digest(base.BASE / "seal.json"),
        "Changed follow-up design or predecessor",
    )
    return doc


def deliver(root, *, build=False):
    plan = design()
    rows = base.benchmark.archive()
    predecessor, prior = base.experiment(rows)
    require(
        read(base.BASE / "report.json") == predecessor
        and unzip(base.BASE / "scores.csv.gz", 12_000_000) == base.ledger(prior),
        "The original comparison no longer reproduces",
    )
    report, choices = base.experiment(rows, plan=PLAN, common_support=True)
    require(prior["growth"] == choices["growth"], "Growth baseline changed")
    new = report["pooled"]["growth_risk"]
    old = predecessor["pooled"]["growth_risk"]
    report["risk_coverage_change"] = {
        "marked": [old["marked"], new["marked"]],
        "attempts": [old["attempts"], new["attempts"]],
        "stress_nanoton": [old["stress_nanoton"], new["stress_nanoton"]],
        "earlier": plan["earlier_study"],
    }
    raw = base.ledger(choices)
    seal = dict(
        plan=PLAN,
        source=base.trigger.release()[1]["scores"],
        execution_allowed=False,
        report=sha256(encode(report, pretty=True)).hexdigest(),
        scores=sha256(raw).hexdigest(),
    )
    if build:
        root.mkdir(parents=True, exist_ok=True)
        for name, value in (
            ("report.json", encode(report, pretty=True)),
            ("scores.csv.gz", gzip.compress(raw, compresslevel=5, mtime=0)),
            ("seal.json", encode(seal, pretty=True)),
        ):
            with (root / name).open("xb") as file:
                file.write(value)
    require(
        read(root / "seal.json") == seal
        and read(root / "report.json", seal["report"]) == report
        and unzip(root / "scores.csv.gz", 12_000_000) == raw,
        "The follow-up policy replay differs from saved evidence",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--build", action="store_true")
    opt.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    if args.build or args.verify:
        document = deliver(args.out, build=args.build)
    else:
        card = read(args.out / "seal.json")
        require(card["plan"] == PLAN and card["execution_allowed"] is False, "Incorrect report")
        document = read(args.out / "report.json", card["report"])
    base.show(document)
    print("Coverage", document["risk_coverage_change"])


if __name__ == "__main__":
    main()
