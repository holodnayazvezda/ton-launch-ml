"""Sequential one-position policy comparison on the frozen R1 early-exit forecasts."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random

from . import trigger_calibration_assess as benchmark
from . import trigger_net as trigger
from .core import END, HOME, TON, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_policy"
PLAN = "6df7818d732bd51f2e92207d517830be2d43c4590a6af3eff75b14a6045e0f01"
METHODS = ("growth", "growth_risk")
WARMUP = "2026-07-11"
DAY = 86400
TRAIL = 14
PRIOR_FLOOR = 100
FALLBACK = 300
TAIL_DENOMINATOR = 50
GROWTH_FLOOR = 0.005
FIXED_BUDGET = 50
AGE_DECISION = 60
AGE_RELEASE = 245
COST = trigger.COST
RISK = dict(down20_low=1, additional_possible_down20=0.25, unsupported_surcharge=0.50, refusal=0.05)


@dataclass(frozen=True)
class Ranked:
    row: benchmark.study.Observation
    decision: int
    day: int
    history_n: int
    prior_ge: int
    score: float
    above_cutoff: bool
    floor: bool

    @property
    def mark(self):
        return not self.row.blocked and self.floor and self.above_cutoff


@dataclass(frozen=True)
class Outcome:
    ranked: Ranked
    reason: str

    @property
    def attempted(self):
        return self.reason == "attempt"


def design():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["schema"] == "ton-lab-policy-1"
        and doc["model_sha256"] == trigger.SEAL
        and doc["records_sha256"] == trigger.release()[1]["scores"]
        and doc["execution_allowed"] is False
        and doc["conditional_only"] is True
        and doc["score_weights"] == RISK
        and tuple(doc["arms"]) == METHODS
        and doc["schedule"]
        == dict(
            warmup_period=WARMUP,
            rolling_days=TRAIL,
            prior_floor=PRIOR_FLOOR,
            prior_fallback_n=FALLBACK,
            target_attempt_denominator=TAIL_DENOMINATOR,
            minimum_growth_probability=GROWTH_FLOOR,
            max_issuer_attempts_per_utc_decision_day=1,
            hold_until_age=AGE_RELEASE,
            pin_attempt_budget=FIXED_BUDGET,
            strict_check=dict(hold_until_age=END, stop_on_unresolved=True),
        ),
        "Changed policy design",
    )
    return doc


def signals(row):
    _, _, up, _, down, possible, unknown, miss = row.rates
    require(
        0 <= down <= possible
        and 0 <= up <= 1
        and unknown + down <= possible + 1e-12
        and up + possible + miss <= 1 + 1e-12,
        "Incoherent archived risk or hit",
    )
    return up, up - down - 0.25 * (possible - down) - 0.50 * unknown - 0.05 * miss


def rankings(rows, *, common_support=False):
    """History for a day is frozen at UTC midnight, even for later intraday decisions."""
    ordered = sorted(rows, key=lambda x: (x.time, x.key))
    require(len({x.key for x in ordered}) == len(ordered), "Duplicate launches")
    scored = [(x, x.time + AGE_DECISION, signals(x)) for x in ordered]
    usable = [(t, p) for x, t, p in scored if not x.blocked]
    history_times = [t for t, _ in usable]
    result = {k: [] for k in METHODS}
    prior_day = None
    references = None
    for row, t, p in scored:
        day = (t // DAY) * DAY
        if prior_day != day:
            hi = bisect_left(history_times, day)
            lo = bisect_left(history_times, day - TRAIL * DAY, hi=hi)
            if hi - lo < PRIOR_FLOOR:
                lo = max(0, hi - FALLBACK)
            references = [
                sorted(
                    -math.inf if common_support and j == 1 and z[0] < GROWTH_FLOOR else z[j]
                    for _, z in usable[lo:hi]
                )
                for j in range(len(METHODS))
            ]
            prior_day = day
        for method, values, score in zip(METHODS, references, p, strict=True):
            n = len(values)
            ge = n - bisect_left(values, score)
            cut = TAIL_DENOMINATOR * (ge + 1) <= n + 1
            if row.period != WARMUP:
                result[method].append(Ranked(row, t, day, n, ge, score, cut, p[0] >= GROWTH_FLOOR))
    return result


def schedule(rows, *, max_attempts=None, release_age=AGE_RELEASE, stop_unknown=False):
    """Single inclusive occupied interval and one attempt per issuer and UTC decision day."""
    require(release_age in (AGE_RELEASE, END), "Unsupported exit window")
    busy = -1
    owner_day = set()
    outcomes = {}
    stopped = False
    attempts = 0
    for x in sorted(rows, key=lambda a: (a.decision, -a.score, a.row.key)):
        identity_day = (x.row.issuer, x.day)
        if not x.mark:
            reason = "below_cutoff"
        elif stopped:
            reason = "unresolved_halt"
        elif max_attempts is not None and attempts >= max_attempts:
            reason = "budget"
        elif x.decision <= busy:
            reason = "occupied"
        elif identity_day in owner_day:
            reason = "issuer_limit"
        else:
            reason = "attempt"
            attempts += 1
            busy = x.row.time + release_age
            owner_day.add(identity_day)
            if stop_unknown and x.row.outcome == 1:
                # The slot already prevents new attempts until the outcome matures.
                stopped = True
        require(x.row.key not in outcomes, "Duplicate decision")
        outcomes[x.row.key] = Outcome(x, reason)
    return outcomes


def stress(row):
    return row.low if row.low is not None else -TON - COST


def summary(choices):
    chosen = [choice.ranked for choice in choices if choice.attempted]
    result = benchmark.selection([x.row for x in chosen])
    n, attempts = len(choices), len(chosen)
    result["attempts"] = result.pop("n")
    result["evaluation_launches"] = n
    result["scoreable_launches"] = sum(not x.ranked.row.blocked for x in choices)
    result["marked"] = sum(x.ranked.mark for x in choices)
    result["mark_frac_scoreable"] = (
        result["marked"] / result["scoreable_launches"] if result["scoreable_launches"] else None
    )
    result["reason_counts"] = dict(sorted(Counter(x.reason for x in choices).items()))
    result["attempt_frac_all"] = attempts / n if n else None
    result["attempt_frac_scoreable"] = (
        attempts / result["scoreable_launches"] if result["scoreable_launches"] else None
    )
    result["known"] = attempts - result["unknown"]
    result["uncertain_sign"] = sum(x.row.low is not None and x.row.low <= 0 < x.row.high for x in chosen)
    result["max_attempts_one_day"] = max(Counter(x.day for x in chosen).values(), default=0)
    result["max_hits_one_day"] = max(
        Counter(x.day for x in chosen if x.row.actual[2]).values(), default=0
    )
    result["stress_nanoton"] = sum(stress(x.row) for x in chosen)
    result["stress_with_refusal_cost_nanoton"] = result["stress_nanoton"] - COST * result["refused"]
    result["stress_without_best_nanoton"] = result["stress_nanoton"] - max(
        [stress(x.row) for x in chosen], default=0
    )
    result["stress_nanoton_per_1000_launches"] = 1000 * result["stress_nanoton"] / n if n else None
    return result


def pair(ref, candidate):
    require(set(candidate) == set(ref), "Mismatched policy comparison")
    return [(x.ranked.row, x.ranked.day, x.attempted, candidate[k].attempted) for k, x in ref.items()]


def delta(row, outcome, method):
    return (outcome[3] - outcome[2]) * (stress(row) if method == "stress" else row.actual[2])


def compare(pairs, *, metric="stress"):
    days = Counter()
    issuers = Counter()
    blocks = defaultdict(lambda: [0, 0])
    for outcome in pairs:
        row, day, _, _ = outcome
        diff = delta(row, outcome, metric)
        days[day] += diff
        issuers[row.issuer] += diff
        group = blocks[day // (3 * DAY)]
        group[0] += 1
        group[1] += diff
    parts = [blocks[k] for k in sorted(blocks)]
    require(parts, "Empty comparison")
    total = sum(v for n, v in parts)
    rng = Random(28122026)
    bootstrap = []
    for _ in range(2000):
        sampled = rng.choices(parts, k=len(parts))
        bootstrap.append(1000 * sum(v for _, v in sampled) / sum(n for n, _ in sampled))
    bootstrap.sort()
    return dict(
        total=total,
        per_1000_launches=1000 * total / len(pairs),
        blocks=len(parts),
        q025=bootstrap[49],
        q975=bootstrap[1949],
        min_without_day=min(total - v for v in days.values()),
        min_without_issuer=min(total - v for v in issuers.values()),
    )


def experiment(rows, *, plan=PLAN, common_support=False):
    rank = rankings(rows, common_support=common_support)
    require(len(rank["growth"]) == len(rank["growth_risk"]) == 8191, "Changed held launches")
    full = {k: schedule(v) for k, v in rank.items()}
    paired = pair(*(full[k] for k in METHODS))
    verify = {k: schedule(v, max_attempts=FIXED_BUDGET) for k, v in rank.items()}
    budget = min(sum(x.attempted for x in v.values()) for v in verify.values())
    require(budget <= FIXED_BUDGET, "Exceeded fixed exposure limit")
    matched = (
        verify
        if budget == FIXED_BUDGET
        else {k: schedule(v, max_attempts=budget) for k, v in rank.items()}
    )
    fixed_result = {k: summary(list(v.values())) for k, v in matched.items()}
    totals = {k: summary(list(v.values())) for k, v in full.items()}
    gate_stats = compare(paired)
    dec = {
        k: summary([v for v in selections.values() if v.ranked.row.period.startswith("dec")])
        for k, selections in full.items()
    }
    ref, alt = (fixed_result[k] for k in METHODS)
    checks = dict(
        chronological_bootstrap=gate_stats["q025"] > 0,
        budget_match_50=budget == FIXED_BUDGET,
        budget_hits=alt["hits"] >= ref["hits"],
        budget_severe=alt["severe"] <= ref["severe"],
        december_stress=dec["growth_risk"]["stress_nanoton"] >= dec["growth"]["stress_nanoton"],
        leave_one_day=gate_stats["min_without_day"] > 0,
        leave_one_issuer=gate_stats["min_without_issuer"] > 0,
    )
    document = dict(
        plan=plan,
        model=trigger.SEAL,
        diagnostic_historical=True,
        conditional_only=True,
        execution_allowed=False,
        pooled=totals,
        december=dec,
        by_period={
            per: {k: summary([v[x.key] for x in rows if x.period == per]) for k, v in full.items()}
            for per in dict.fromkeys(x.period for x in rows if x.period != WARMUP)
        },
        checks=checks,
        passed_historical=all(checks.values()),
        primary=gate_stats,
        paired_hits=compare(paired, metric="hits"),
        both_attempted=sum(a and b for _, _, a, b in paired),
        only_baseline_attempted=sum(a and not b for _, _, a, b in paired),
        only_candidate_attempted=sum(b and not a for _, _, a, b in paired),
        budget_matched=fixed_result,
        matched_n=budget,
        matching_note=("fixed_50" if budget == FIXED_BUDGET else "retrospective_common_count"),
        budget_last_decision={
            k: max((v.ranked.decision for v in vals.values() if v.attempted), default=None)
            for k, vals in matched.items()
        },
        unresolved_and_hold_sensitivity={
            k: summary(list(schedule(v, release_age=END, stop_unknown=True).values()))
            for k, v in rank.items()
        },
    )
    return document, full


def ledger(full):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "key",
            "t0",
            "period",
            "creator",
            "class",
            "low_nanoton",
            "high_nanoton",
            *(k + "_" + s for k in METHODS for s in ("score", "history_n", "prior_ge", "decision")),
        ]
    )
    for key, base in full[METHODS[0]].items():
        x = base.ranked.row
        writer.writerow(
            [
                key,
                x.time,
                x.period,
                x.issuer,
                x.outcome,
                x.low,
                x.high,
                *(v for k in METHODS for v in decision(full[k][key])),
            ]
        )
    return buf.getvalue().encode()


def decision(outcome):
    x = outcome.ranked
    return x.score, x.history_n, x.prior_ge, outcome.reason


def deliver(root, *, build=False):
    design()
    report, choices = experiment(benchmark.archive())
    raw = ledger(choices)
    seal = dict(
        plan=PLAN,
        source=trigger.release()[1]["scores"],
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
        "The policy replay differs from saved evidence",
    )
    return report


def show(doc):
    for group in ("pooled", "budget_matched", "december", "unresolved_and_hold_sensitivity"):
        print(group)
        print("arm           tries   hits   severe   open  stress TON  finite bounds TON")
        for arm, card in doc[group].items():
            low, high = card["finite_bound_nanoton"]
            print(
                f"{arm:<13} {card['attempts']:5} {card['hits']:6} {card['severe']:8} {card['unknown']:6}"
                f" {card['stress_nanoton'] / TON:+11.4f}  [{low / TON:+.4f}, {high / TON:+.4f}]"
            )
    print(
        "Primary paired stress, TON per 1,000 launches",
        [round(doc["primary"][k] / TON, 5) for k in ("per_1000_launches", "q025", "q975")],
    )
    print("Passed historical gate", doc["passed_historical"], doc["checks"])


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
    show(document)


if __name__ == "__main__":
    main()
