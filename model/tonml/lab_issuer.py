"""Walk-forward creator residual diagnostic on the frozen R1 scoring cohorts."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from . import trigger_calibration as calibration
from . import trigger_calibration_assess as assessment
from .core import END, HOME, digest, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_issuer"
PLAN = "c5bc2f8e76ab1d077b2fd47c80b2243256ec8fb67f8d81f4cb0f3f1ef83cbb48"
TAGS = (calibration.REF, "issuer_residual", "cohort_residual")
GROUPS = ("first_seen", "mature_1_to_9", "mature_10_plus")
HALF_LIFE_SECONDS = 28 * calibration.DAY


def plan():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["baseline_release"] == calibration.base.SEAL
        and spec["baseline_prediction_digest"] == calibration.design()["input_scores"]
        and spec["target"] == calibration.GOAL
        and spec["execution_allowed"] is False,
        "Unexpected creator study plan",
    )
    return spec


def group(n):
    return GROUPS[0 if n == 0 else 1 if n < 10 else 2]


def datum(row):
    """Use a conditional event given an executable, finite outcome."""
    if row.blocked or row.outcome < 2:
        return None
    p = row.rates[assessment.GOAL]
    others = 1 - row.rates[6] - row.rates[7] - p
    if min(p, others) <= 0:
        return None
    return p, others, row.outcome == calibration.HIT_CLASS


def offset(records, cutoff, *, balance=False):
    if not records:
        return 0.0
    require(all(row.time + END <= cutoff for row, _ in records), "Future label in creator estimate")
    issuers = Counter(row.issuer for row, _ in records) if balance else {}
    return calibration.solve(
        [
            (
                *value,
                math.exp2(-(cutoff - row.time) / HALF_LIFE_SECONDS)
                / (issuers[row.issuer] if balance else 1),
            )
            for row, value in records
        ]
    )


def replay(rows):
    require(
        all(a.time <= b.time for a, b in zip(rows, rows[1:]))
        and len({row.key for row in rows}) == len(rows),
        "Disordered or duplicated archive",
    )
    matured = Counter()
    issuer_samples = defaultdict(list)
    cohort_samples = defaultdict(list)
    assigned = {}
    day = latest = None
    cursor = 0
    for row in rows:
        cutoff = row.time // calibration.DAY * calibration.DAY
        if cutoff != day:
            while cursor < len(rows) and rows[cursor].time + END <= cutoff:
                past = rows[cursor]
                latest = past.time + END
                matured[past.issuer] += 1
                value = datum(past)
                if value is not None:
                    issuer_samples[past.issuer].append((past, value))
                    cohort_samples[assigned[past.key]].append((past, value))
                cursor += 1
            day = cutoff
            cohort_offsets = {k: offset(cohort_samples[k], day, balance=True) for k in GROUPS}
            issuer_offsets = {}
        issuer = row.issuer
        n = matured[issuer]
        batch = assigned[row.key] = group(n)
        if issuer not in issuer_offsets:
            issuer_offsets[issuer] = offset(issuer_samples[issuer], cutoff)
        a = issuer_offsets[issuer]
        b = cohort_offsets[batch]
        result = {
            TAGS[0]: row.rates,
            TAGS[1]: calibration.adjusted(row.rates, a, row.blocked),
            TAGS[2]: calibration.adjusted(row.rates, b, row.blocked),
        }
        yield (
            row,
            result,
            dict(
                cutoff=cutoff,
                latest_available=latest,
                group=batch,
                mature=n,
                mature_finite=len(issuer_samples[issuer]),
                issuer_offset=a,
                cohort_offset=b,
            ),
        )


def split_report(rows):
    cohorts = {k: [r for r in rows if r[2]["group"] == k] for k in GROUPS}
    leader = Counter(
        row.issuer
        for row, _, _ in sorted(rows, key=lambda x: (-x[1][calibration.REF][assessment.GOAL], x[0].key))[
            :99
        ]
    )
    owner, count = sorted(leader.items(), key=lambda x: (-x[1], x[0]))[0]
    outsider = [r for r in rows if r[0].issuer != owner]
    return dict(
        cohorts={k: assessment.scores(v, tags=TAGS) for k, v in cohorts.items()},
        december_cohorts={
            k: assessment.scores([a for a in v if a[0].period.startswith("dec")], tags=TAGS)
            for k, v in cohorts.items()
        },
        omit_r1_top_issuer=dict(
            issuer_hash=owner,
            member_top_99=count,
            observations_removed=len(rows) - len(outsider),
            hits_removed=sum(x.actual[assessment.GOAL] for x, _, _ in rows if x.issuer == owner),
            metrics=assessment.scores(outsider, tags=TAGS),
        ),
        nonzero_updates={
            k: sum(r[1][t][assessment.GOAL] != r[1][calibration.REF][assessment.GOAL] for r in rows)
            for k, t in zip(("issuer", "cohort"), TAGS[1:], strict=True)
        },
    )


def log_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    cols = (
        "cutoff",
        "latest_available",
        "group",
        "mature",
        "mature_finite",
        "issuer_offset",
        "cohort_offset",
    )
    writer.writerow(["key", "t0", "period", "creator_hash", "target", *cols, *TAGS])
    for row, scores, meta in rows:
        writer.writerow(
            [
                row.key,
                row.time,
                row.period,
                row.issuer,
                row.actual[assessment.GOAL],
                *(meta[k] for k in cols),
                *(scores[tag][assessment.GOAL] for tag in TAGS),
            ]
        )
    return buffer.getvalue().encode()


def deliver(out, *, build=False):
    spec = plan()
    rows = list(replay(assessment.archive()))
    require(len(rows) == spec["study_rows"], "Unexpected creator experiment population")
    report = assessment.evaluate(rows, tags=TAGS, plan=PLAN) | split_report(rows)
    raw = log_bytes(rows)
    report_bytes = encode(report, pretty=True)
    seal = dict(
        plan=PLAN,
        baseline=spec["baseline_release"],
        report=sha256(report_bytes).hexdigest(),
        scores=sha256(raw).hexdigest(),
        execution_allowed=False,
        eligibility_uses_r2_guard=True,
    )
    if build:
        out.mkdir(parents=True, exist_ok=True)
        for name, body in (
            ("report.json", report_bytes),
            ("scores.csv.gz", gzip.compress(raw, compresslevel=5, mtime=0)),
            ("seal.json", encode(seal, pretty=True)),
        ):
            with (out / name).open("xb") as file:
                file.write(body)
    require(
        read(out / "seal.json") == seal
        and read(out / "report.json", seal["report"]) == report
        and unzip(out / "scores.csv.gz", 15_000_000) == raw,
        "Creator residual replay differs",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    if args.build or args.verify:
        report = deliver(args.out, build=args.build)
    else:
        seal = read(args.out / "seal.json")
        require(
            seal["plan"] == PLAN and seal["baseline"] == plan()["baseline_release"],
            "Invalid creator report",
        )
        report = read(args.out / "report.json", seal["report"])
    if args.json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    else:
        assessment.show(report)
        for tag, group in report["cohorts"].items():
            print(
                tag,
                group[calibration.REF]["n"],
                {k: round(p["log_loss"], 6) for k, p in group.items() if p["n"]},
            )
        print(
            "Excluded main creator",
            report["omit_r1_top_issuer"]["observations_removed"],
            "launches. Archived evaluation only.",
        )
        print("Seal", digest(args.out / "seal.json"))


if __name__ == "__main__":
    main()
