"""Independently audit the ordinal historical guard and match causal attempt counts."""

from __future__ import annotations

import argparse
import csv
import io
import math
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from random import Random
from statistics import fmean

from . import lab_finite_gate as ordinal
from . import lab_legacy_policy as legacy
from .core import HOME, TON, digest, encode, iso, read, require, utc
from .price_assess import unzip

BASE = HOME / "lab_ordinal_policy"
PLAN = "7a462b5d95eb99fa93f384a995c64d7f68f2a37a6f03d21c31e76a64cd1dc822"
DEC, PROTECTED = utc("2026-12-01"), utc("2026-12-28")
ARMS = ("R1", ordinal.MIX)
MODEL = ordinal.MODEL


def design():
    plan = read(BASE / "plan.json", PLAN)
    require(
        plan["baseline"] == MODEL.SEAL
        and tuple(plan["arms"]) == ARMS
        and tuple(map(tuple, plan["budgets"])) == legacy.DENSITY
        and plan["schedule"] == digest(legacy.BASE / "seal.json")
        and plan["cash_audit"] == digest(legacy.cash.BASE / "seal.json")
        and plan["execution_allowed"] is False
        and plan["network_requests"] == 0,
        "Changed ordinal policy plan",
    )
    return plan


def aligned(rows, plan):
    seal = read(ordinal.BASE / "seal.json", plan["ordinal"])
    require(
        seal["baseline"] == MODEL.SEAL
        and seal["plan"] == ordinal.PLAN
        and seal["execution_allowed"] is False,
        "Wrong ordinal scores",
    )
    fits = read(ordinal.BASE / "fits.json", seal["fits"])
    source = read(ordinal.BASE / "report.json", seal["report"])
    raw = unzip(ordinal.BASE / "scores.csv.gz", 15_000_000)
    require(sha256(raw).hexdigest() == seal["scores"], "Unsealed score sheet")
    refs = {x.key: x for x in rows}
    predictions = {}
    endpoints = Counter()
    for item in csv.DictReader(io.StringIO(raw.decode())):
        x = refs.pop(item["key"])
        fit = fits[x.period]
        vals = tuple(float(item[name + "_up20_low"]) for name in ordinal.TAGS)
        y = int(item["observed"])
        require(
            int(item["latest_available"]) == fit["latest"]
            and int(item["cutoff"]) == fit["cutoff"]
            and fit["latest"] <= fit["cutoff"] <= x.time == int(item["t0"]) < PROTECTED
            and x.period == item["period"]
            and x.issuer == item["creator"]
            and y == x.actual[2] == int(x.low is not None and 5 * x.low >= TON)
            and vals[0] == x.rates[2]
            and all(0 <= p <= 1 for p in vals)
            and (not x.blocked or len(set(vals)) == 1)
            and abs(vals[3] - (0.25 * vals[2] + 0.75 * vals[0])) <= 1e-14,
            "Historical cutoff, endpoint or mixture changed",
        )
        predictions[x.key] = vals
        if x.outcome >= 2:
            require(
                x.low is not None and x.high is not None and x.low <= x.high, "Missing finite endpoints"
            )
            endpoints[(int(5 * x.low >= TON), int(5 * x.high >= TON))] += 1
    finite = [endpoints[v] for v in ((0, 0), (0, 1), (1, 1))]
    require(not refs and len(rows) == 9886 and finite[1:] == [345, 89], "Wrong historical membership")
    return predictions, source, finite, fits


def point_loss(p, y):
    return -math.log(max(1e-15, p if y else 1 - p))


def independent_metrics(pairs):
    n = len(pairs)
    y = sum(q for _, q in pairs)
    seen = positives = 0
    ap = []
    for _, tie in groupby(sorted(pairs, reverse=True), key=lambda x: x[0]):
        values = [q for _, q in tie]
        new_hits = sum(values)
        seen += len(values)
        positives += new_hits
        ap.append(new_hits / y * (positives / seen) if y else 0)
    return dict(
        n=n,
        positive=y,
        log_loss=fmean(point_loss(p, q) for p, q in pairs),
        brier=fmean((p - q) ** 2 for p, q in pairs),
        expected=math.fsum(p for p, _ in pairs),
        ap=math.fsum(ap) if 0 < y < n else None,
    )


def clustered_guard(rows, predictions, j, group):
    blocks = defaultdict(list)
    for x in rows:
        rates = predictions[x.key]
        y = x.actual[2]
        blocks[group(x)].append(point_loss(rates[j], y) - point_loss(rates[0], y))
    totals = [(len(blocks[key]), math.fsum(blocks[key])) for key in sorted(blocks)]
    rng = Random(28122026)
    estimates = []
    for _ in range(2000):
        selected = rng.choices(totals, k=len(totals))
        estimates.append(math.fsum(s for _, s in selected) / sum(n for n, _ in selected))
    estimates.sort()
    return dict(
        groups=len(totals),
        delta=math.fsum(s for _, s in totals) / len(rows),
        upper_1_minus_alpha_over_three=estimates[math.ceil(2000 * (1 - 0.05 / 3)) - 1],
    )


def guard(rows, predictions, source):
    def metrics(subset):
        return {
            tag: independent_metrics([(predictions[x.key][j], x.actual[2]) for x in subset])
            for j, tag in enumerate(ordinal.TAGS)
        }

    results = {
        "overall": metrics(rows),
        "december": metrics([x for x in rows if x.period.startswith("dec")]),
    }
    periods = {name: metrics([x for x in rows if x.period == name]) for name in source["periods"]}
    for key, block in (
        ("overall", results["overall"]),
        ("december", results["december"]),
        *periods.items(),
    ):
        for tag, stat in block.items():
            other = source[key][tag] if key in results else source["periods"][key][tag]
            require(
                all(other[k] == v if v is None else abs(v - other[k]) < 1e-12 for k, v in stat.items()),
                "Independently computed classifier score diverged",
            )
    groups = {"time_blocks": lambda x: x.time // (3 * 86400), "issuers": lambda x: x.issuer}
    clustered = {}
    for j, name in enumerate(ordinal.TAGS[1:], 1):
        tested = source["comparison"][name]
        grouped = {k: clustered_guard(rows, predictions, j, group) for k, group in groups.items()}
        require(
            all(all(abs(tested[k][q] - v) < 1e-12 for q, v in g.items()) for k, g in grouped.items()),
            "Independent historical cluster guard diverged",
        )
        clustered[name] = grouped

    reference = results["overall"][ordinal.REF]
    dec_reference = results["december"][ordinal.REF]
    control = results["overall"][ordinal.DIRECT]
    eligible = []
    checks_per_arm = {}
    for name in ordinal.TAGS[1:]:
        row = results["overall"][name]
        checks = dict(
            ap=row["ap"] >= reference["ap"],
            log_loss=row["log_loss"] < reference["log_loss"],
            brier=row["brier"] < reference["brier"],
            expected_error=abs(row["expected"] - row["positive"])
            < abs(reference["expected"] - reference["positive"]),
            december=results["december"][name]["log_loss"] < dec_reference["log_loss"],
            periods=sum(p[name]["log_loss"] < p[ordinal.REF]["log_loss"] for p in periods.values()) >= 4,
            mean_six=source["mean_six"][name] <= source["mean_six"][ordinal.REF],
            **{k: v["upper_1_minus_alpha_over_three"] < 0 for k, v in clustered[name].items()},
        )
        require(checks == source["comparison"][name]["checks"], "Historical gate diverged")
        checks_per_arm[name] = checks
        if (
            name != ordinal.DIRECT
            and all(checks.values())
            and row["log_loss"] < control["log_loss"]
            and row["ap"] >= control["ap"]
        ):
            eligible.append(name)
    require(eligible == source["eligible_for_prospective"], "Independent eligibility diverged")

    calendar = [x for x in rows if DEC <= x.time < PROTECTED]
    missing_dec = [x for x in calendar if not x.period.startswith("dec")]
    return dict(
        **results,
        december_calendar_historical_only=metrics(calendar),
        december_calendar_unrepresented_by_guard_aliases=dict(Counter(x.period for x in missing_dec)),
        clock_by_period={
            tag: [
                iso(min(x.time for x in rows if x.period == tag)),
                iso(max(x.time for x in rows if x.period == tag)),
            ]
            for tag in periods
        },
        paired=clustered,
        checks=checks_per_arm,
        eligible=eligible,
        mean_six_source="Full endpoint marginals separately reproduced by tonml.lab_finite_gate --verify",
    )


def policy(rows, predictions):
    scores = {key: (values[0], values[3]) for key, values in predictions.items()}
    labels = legacy.cash.connect(rows)
    archive = read(legacy.BASE / "seal.json")
    frozen_reference = read(legacy.BASE / "report.json", archive["report"])
    result = {}
    for pct, count in legacy.DENSITY:
        # The older helper names its generic second score column "support_blend".
        ranks = legacy.rankings(rows, scores, pct)
        full = {
            name: legacy.base.schedule(ranks[key])
            for name, key in zip(ARMS, legacy.METHODS, strict=True)
        }
        fixed = {
            name: legacy.base.schedule(ranks[key], max_attempts=count)
            for name, key in zip(ARMS, legacy.METHODS, strict=True)
        }
        totals = {name: legacy.money(items, labels) for name, items in fixed.items()}
        free = {name: legacy.money(items, labels) for name, items in full.items()}
        code = str(pct) + "pct"
        old = frozen_reference["comparisons"][code]
        require(
            totals[ARMS[0]] == old["fixed_attempts"][ARMS[0]]
            and free[ARMS[0]] == old["all_utc_period"][ARMS[0]],
            "Published R1 policy changed",
        )
        ref, variant = (totals[name] for name in ARMS)
        df = legacy.compare(*[fixed[name] for name in ARMS], labels)
        d = (df["base"], df["extra_cost"])
        checks = dict(
            matched=ref["attempts"] == variant["attempts"] == count,
            bootstrap_lower_above_zero=d[0]["bootstrap"]["q025"] > 0,
            positive_stress_difference=all(v["stress_delta_nt"] > 0 for v in d),
            positive_after_exclusions=all(
                v["min_delta_nt"] > 0 for p in d for v in p["exclude_one"].values()
            ),
            no_fewer_up20=variant["hits"] >= ref["hits"],
            no_more_severe=variant["severe"] <= ref["severe"],
        )
        result[code] = dict(
            fixed_budget=count,
            checks=checks,
            all_checks_passed=all(checks.values()),
            attempts_after_budget=totals,
            uncapped=free,
            paired=df,
        )
    return result


def deliver(root, *, build=False):
    plan = design()
    rows = legacy.base.benchmark.archive()
    predictions, source, finite, fits = aligned(rows, plan)
    result = dict(
        plan=PLAN,
        ordinal=plan["ordinal"],
        schedule=plan["schedule"],
        execution_allowed=False,
        network_requests=0,
        historical_only=True,
        finite_interval_labels=dict(nonhit=finite[0], straddler=finite[1], hit=finite[2]),
        final_fit=dict(
            fit_cutoff=iso(fits["final"]["cutoff"]), latest_mature=iso(fits["final"]["latest"])
        ),
        classifier_guard=guard(rows, predictions, source),
        cash_policy=policy(rows, predictions),
    )
    body = encode(result, pretty=True)
    seal = dict(
        plan=PLAN, report=sha256(body).hexdigest(), ordinal=plan["ordinal"], execution_allowed=False
    )
    if build:
        root.mkdir(parents=True, exist_ok=True)
        for name, content in (("report.json", body), ("seal.json", encode(seal, pretty=True))):
            with (root / name).open("xb") as file:
                file.write(content)
    require(
        read(root / "seal.json") == seal and (root / "report.json").read_bytes() == body,
        "Audit replay changed",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    report = deliver(args.out, build=args.build)
    print("Historical eligibility", report["classifier_guard"]["eligible"])
    print("Finite endpoints", report["finite_interval_labels"])
    for code, result in report["cash_policy"].items():
        print(code, result["checks"], result["paired"]["base"]["stress_delta_nt"])


if __name__ == "__main__":
    main()
