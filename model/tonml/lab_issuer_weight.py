"""Paired weighted score diagnostics for two already frozen R1 forecasts."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from random import Random

from . import lab_issuer as parent
from .core import encode, iso, read, require, utc

PLAN = "6fcc71750f10556d4f48fc663b8cda43f0492d7f0b1cf32e29dde667068f0ff4"
BASE = parent.BASE
TAGS = parent.TAGS[:2]
ESTIMANDS = ("launch", "utc_day", "creator", "creator_day")
DRAWS = 2000
SEED = 28122026
DAY = parent.calibration.DAY
GOAL = parent.assessment.GOAL


def plan():
    spec = read(BASE / "weight_plan.json", PLAN)
    seal = read(BASE / "seal.json", spec["parent_seal"])
    require(
        seal["plan"] == parent.PLAN
        and spec["baseline_release"] == seal["baseline"]
        and tuple(spec["forecasts"]) == TAGS
        and spec["execution_allowed"] is False,
        "Unexpected weighted score protocol",
    )
    return spec, seal


def day_for(x):
    return x.time // DAY


def weighted_ap(triples):
    """Weighted AP with each complete probability tie in the same precision bin."""
    hit_total = math.fsum(y * w for _, y, w in triples)
    total = math.fsum(w for _, _, w in triples)
    if not 0 < hit_total < total:
        return None
    predicted = hits = 0.0
    pieces = []
    for _, tied in groupby(sorted(triples, key=lambda x: x[0], reverse=True), lambda x: x[0]):
        pair = tuple(tied)
        positive = math.fsum(y * w for _, y, w in pair)
        hits += positive
        predicted += math.fsum(w for _, _, w in pair)
        pieces.append(positive / hit_total * hits / predicted)
    return math.fsum(pieces)


def unit(x, estimand):
    if estimand == "utc_day":
        return day_for(x)
    if estimand == "creator":
        return x.issuer
    if estimand == "creator_day":
        return x.issuer, day_for(x)
    return x.key


def weights_for(rows, estimand):
    counts = Counter(unit(x, estimand) for x, _, _ in rows)
    return [1 / counts[unit(x, estimand)] for x, _, _ in rows]


def rates_for(rows, weights):
    total = math.fsum(weights)
    scores = {}
    for model in TAGS:
        triples = [
            (p[model][GOAL], x.actual[GOAL], w) for (x, p, _), w in zip(rows, weights, strict=True)
        ]
        scores[model] = dict(
            log_loss=math.fsum(w * parent.assessment.loss(p, y) for p, y, w in triples) / total,
            brier=math.fsum(w * (p - y) ** 2 for p, y, w in triples) / total,
            ap=weighted_ap(triples),
            forecast_rate=math.fsum(w * p for p, _, w in triples) / total,
            observed_rate=math.fsum(w * y for _, y, w in triples) / total,
        )
    return scores


def bootstrap(strata):
    rng = Random(SEED)
    values = []
    totals = [b for stratum in strata for b in stratum]
    n = math.fsum(v[0] for v in totals)
    ll = math.fsum(v[1] for v in totals)
    brier = math.fsum(v[2] for v in totals)
    for _ in range(DRAWS):
        selected = [b for stratum in strata for b in rng.choices(stratum, k=len(stratum))]
        mass = math.fsum(v[0] for v in selected)
        if mass:
            values.append(
                (math.fsum(v[1] for v in selected) / mass, math.fsum(v[2] for v in selected) / mass)
            )
    require(values and n and len(totals) > 1, "Insufficient bootstrap support")
    out = {}
    for i, key, value in ((1, "log_loss", ll), (2, "brier", brier)):
        scored = sorted(v[i - 1] for v in values)
        loo = [(value - b[i]) / (n - b[0]) for b in totals if b[0] < n]
        out[key] = dict(
            delta=value / n,
            q025=scored[math.ceil(0.025 * len(scored)) - 1],
            q975=scored[math.ceil(0.975 * len(scored)) - 1],
            leave_one_min=min(loo),
            leave_one_max=max(loo),
        )
    return dict(
        draws=len(values),
        empty_draws_rejected=DRAWS - len(values),
        blocks=len(totals),
        zero_weight_blocks=sum(b[0] == 0 for b in totals),
        intervals=out,
    )


def aggregate(values):
    return tuple(math.fsum(v[i] for v in values) for i in range(3))


def paired(rows, weights, segments):
    by_creator = {}
    by_day = {}
    for (x, p, _), w in zip(rows, weights, strict=True):
        y = x.actual[GOAL]
        a, b = (p[tag][GOAL] for tag in TAGS)
        value = (
            w,
            w * (parent.assessment.loss(b, y) - parent.assessment.loss(a, y)),
            w * ((b - y) ** 2 - (a - y) ** 2),
        )
        by_creator.setdefault(x.issuer, []).append(value)
        by_day.setdefault(day_for(x), []).append(value)
    creators = [[aggregate(by_creator[x]) for x in sorted(by_creator)]]
    days = [
        [
            aggregate([x for day in range(start, min(hi, start + 3)) for x in by_day.get(day, ())])
            for start in range(lo, hi, 3)
        ]
        for lo, hi in segments
    ]
    return dict(creator_bootstrap=bootstrap(creators), calendar_bootstrap=bootstrap(days))


def calendar(rows, spec, segments):
    by_day = {}
    for x, p, m in rows:
        by_day.setdefault(day_for(x), []).append((x, p, m))
    omitted = {utc(d) // DAY for d in spec["calendar"]["explicit_omissions"]}
    result = []
    for lo, hi in segments:
        view = []
        for day in range(lo, hi):
            sample = by_day.get(day, [])
            require(not (day in omitted and sample), "A source omission has scored rows")
            date = iso(day * DAY)[:10]
            status = (
                "scored" if sample else "known_source_omission" if day in omitted else "no_scored_rows"
            )
            view.append(
                dict(
                    date=date,
                    rows=len(sample),
                    events=sum(r[0].actual[GOAL] for r in sample),
                    status=status,
                    scores=rates_for(sample, [1] * len(sample)) if sample else None,
                )
            )
        result.append(dict(first=view[0]["date"], last=view[-1]["date"], days=view))
    return result


def estimate(rows, spec):
    segments = [(utc(a) // DAY, utc(b) // DAY) for a, b in spec["calendar"]["periods"]]
    require(
        all(sum(lo <= day_for(x) < hi for lo, hi in segments) == 1 for x, _, _ in rows),
        "Scored launch outside expected UTC segments",
    )
    days = calendar(rows, spec, segments)
    counts = Counter(x["status"] for span in days for x in span["days"])
    result = {}
    for key in ESTIMANDS:
        w = weights_for(rows, key)
        total = math.fsum(w)
        result[key] = dict(
            groups=len({unit(row, key) for row, _, _ in rows}),
            total_weight=total,
            max_observation_weight=max(w) / total,
            effective_row_count=total**2 / math.fsum(v * v for v in w),
            scores=rates_for(rows, w),
            paired=paired(rows, w, segments),
        )
    return dict(
        plan=PLAN,
        parent=spec["parent_seal"],
        execution_allowed=False,
        rows=len(rows),
        events=sum(x.actual[GOAL] for x, _, _ in rows),
        estimate=result,
        calendar=dict(
            segments=days,
            day_counts=dict(counts),
            days_with_events=sum(0 < r["events"] for s in days for r in s["days"]),
            days_with_two_classes=sum(0 < r["events"] < r["rows"] for s in days for r in s["days"]),
            out_of_scope_gap_days=sum(b[0] - a[1] for a, b in zip(segments, segments[1:])),
        ),
    )


def deliver(root, *, build=False):
    spec, seal = plan()
    rows = list(parent.replay(parent.assessment.archive()))
    require(
        sha256(parent.log_bytes(rows)).hexdigest() == seal["scores"], "Creator benchmark replay changed"
    )
    result = estimate(rows, spec)
    raw = encode(result, pretty=True)
    label = dict(
        plan=PLAN, parent=spec["parent_seal"], execution_allowed=False, report=sha256(raw).hexdigest()
    )
    if build:
        root.mkdir(parents=True, exist_ok=True)
        for name, value in (
            ("weight_report.json", raw),
            ("weight_seal.json", encode(label, pretty=True)),
        ):
            with (root / name).open("xb") as file:
                file.write(value)
    require(
        read(root / "weight_seal.json") == label
        and read(root / "weight_report.json", label["report"]) == result,
        "Weighted analysis replay changed",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    if args.build or args.verify:
        result = deliver(args.out, build=args.build)
    else:
        label = read(args.out / "weight_seal.json")
        require(
            label["plan"] == PLAN and label["parent"] == plan()[0]["parent_seal"], "Wrong weight report"
        )
        result = read(args.out / "weight_report.json", label["report"])
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        print(
            "Weights        R1 log loss  Candidate  R1 AP     Candidate AP  Δ LL 95% by day and creator"
        )
        for key in ESTIMANDS:
            value = result["estimate"][key]
            a, b = (value["scores"][tag] for tag in TAGS)
            intervals = [
                tuple(round(value["paired"][k]["intervals"]["log_loss"][q], 6) for q in ("q025", "q975"))
                for k in ("calendar_bootstrap", "creator_bootstrap")
            ]
            print(
                f"{key:14} {a['log_loss']:.6f}    {b['log_loss']:.6f}   {a['ap']:.5f}   {b['ap']:.5f}    {intervals}"
            )
        cal = result["calendar"]
        print(
            "Calendar",
            cal["day_counts"],
            "with events",
            cal["days_with_events"],
            "out of scope",
            cal["out_of_scope_gap_days"],
        )


if __name__ == "__main__":
    main()
