"""Replay held launch scores with a fixed decision-age clock and one simulated slot."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from random import Random

from . import lab_policy as policy
from . import lab_policy_cash as cash
from . import lab_signed_value as signed
from .core import END, iso, require
from .exit_trigger_engine import Result
from .lab_ordinal_riskcap import path_stats

AGES = (30, 60)
MODES = ("growth", "signed", "rank")
AFTER_DECISION = 185
BUDGET = policy.FIXED_BUDGET


@dataclass(frozen=True)
class Launch:
    key: str
    t0: int
    period: str
    creator: str
    blocked: bool
    score: float
    outcome: Result
    decision: int

    @property
    def day(self):
        return (self.decision // policy.DAY) * policy.DAY


@dataclass(frozen=True)
class Choice:
    launch: Launch
    marked: bool
    reason: str

    @property
    def attempted(self):
        return self.reason == "attempt"


def _launches(rows, age):
    seen = set()
    result = []
    for row in rows:
        key, t0, period, creator, blocked, score, outcome = (
            row[name] for name in ("key", "t0", "period", "creator", "blocked", "score", "outcome")
        )
        require(
            isinstance(key, str)
            and bool(key)
            and key not in seen
            and type(t0) is int
            and t0 >= 0
            and isinstance(period, str)
            and bool(period)
            and isinstance(creator, str)
            and type(blocked) is bool
            and not isinstance(score, bool)
            and isfinite(score)
            and 0 <= score <= 1
            and isinstance(outcome, Result)
            and outcome.allowed,
            "Invalid or duplicate held launch",
        )
        cash.endpoints(outcome)
        seen.add(key)
        result.append(Launch(key, t0, period, creator, blocked, score, outcome, t0 + age))
    return sorted(result, key=lambda x: (x.decision, x.key))


def _marks(launches, mode):
    if mode == "signed":
        return {x.key: not x.blocked and x.score > 0.5 for x in launches}

    usable = [(x.decision, x.score) for x in launches if not x.blocked]
    times = [t for t, _ in usable]
    result = {}
    day, scores = None, []
    for launch in launches:
        if day != launch.day:
            day = launch.day
            end = bisect_left(times, day)
            start = bisect_left(times, day - policy.TRAIL * policy.DAY, hi=end)
            if end - start < policy.PRIOR_FLOOR:
                start = max(0, end - policy.FALLBACK)
            scores = sorted(score for _, score in usable[start:end])
        n = len(scores)
        rank = n - bisect_left(scores, launch.score) + 1
        result[launch.key] = (
            not launch.blocked
            and (mode != "growth" or launch.score >= policy.GROWTH_FLOOR)
            and 100 * rank <= 2 * (n + 1)
        )
    return result


def _schedule(launches, marked, *, budget=None, strict=False):
    choices = []
    occupied_until = -1
    attempted_creators = set()
    attempts = 0
    stopped = False
    for launch in sorted(launches, key=lambda x: (x.decision, -x.score, x.key)):
        identity = (launch.creator, launch.day)
        mark = marked[launch.key]
        if not mark:
            reason = "below_cutoff"
        elif stopped:
            reason = "unresolved_halt"
        elif budget is not None and attempts >= budget:
            reason = "budget"
        elif launch.decision <= occupied_until:
            reason = "occupied"
        elif identity in attempted_creators:
            reason = "issuer_limit"
        else:
            reason = "attempt"
            attempted_creators.add(identity)
            attempts += 1
            occupied_until = launch.t0 + END if strict else launch.decision + AFTER_DECISION
            stopped = strict and launch.outcome.status == "unknown"
        choices.append(Choice(launch, mark, reason))
    return choices


def _lower(outcome, pair=signed.PAIR, refusal=signed.REFUSAL):
    return cash.totals([outcome], pair=pair, refusal=refusal)["open_loss_nt"][0]


def _ratio(num, den):
    return num / den if den else None


def _sensitivity(choices, include_intervals=False):
    population = [(c.launch, _lower(c.launch.outcome) if c.attempted else 0) for c in choices]
    by_day, by_creator = Counter(), Counter()
    for launch, value in population:
        by_day[launch.day] += value
        by_creator[launch.creator] += value
    total = sum(v for _, v in population)
    result = {
        "without_best_launch_nt": total - max((v for _, v in population), default=0),
        "without_best_day_nt": total - max(by_day.values(), default=0),
        "without_best_creator_nt": total - max(by_creator.values(), default=0),
    }
    if include_intervals:
        result["series"] = {
            "three_days": _interval(population, lambda x: x.day // (3 * policy.DAY)),
            "issuer": _interval(population, lambda x: x.creator),
        }
        require(all(v["value_nt"] == total for v in result["series"].values()), "Bootstrap sum differs")
    return result


def _interval(population, group):
    totals = defaultdict(lambda: [0, 0])
    for launch, value in population:
        bucket = totals[group(launch)]
        bucket[0] += 1
        bucket[1] += value
    blocks = [totals[key] for key in sorted(totals)]
    interval = [0.0, 0.0]
    if blocks:
        rng = Random(29122026)
        draws = []
        for _ in range(2000):
            batch = rng.choices(blocks, k=len(blocks))
            draws.append(1000 * sum(v for _, v in batch) / sum(n for n, _ in batch))
        draws.sort()
        interval = [draws[49], draws[1949]]
    total = sum(value for _, value in blocks)
    return {
        "groups": len(blocks),
        "n": len(population),
        "value_nt": total,
        "without_best_group_nt": total - max((v for _, v in blocks), default=0),
        "per_1000_nt": interval,
    }


def _summary(choices, sensitivity):
    attempted = [c.launch for c in choices if c.attempted]
    outcomes = [x.outcome for x in attempted]
    labels = [cash.endpoints(q) for q in outcomes]
    count, n = len(attempted), len(choices)
    scoreable = sum(not c.launch.blocked for c in choices)
    marked = sum(c.marked for c in choices)
    by_cost = {
        "base": cash.totals(outcomes),
        "refusal_only": cash.totals(outcomes, refusal=signed.REFUSAL),
        "extra_pair_cost": cash.totals(outcomes, pair=signed.PAIR, refusal=signed.REFUSAL),
    }
    lower_path = {
        "base": path_stats(_lower(q, policy.COST, 0) for q in outcomes),
        "surcharge": path_stats(_lower(q) for q in outcomes),
    }
    require(
        lower_path["base"]["ending_lower_nt"] == by_cost["base"]["open_loss_nt"][0]
        and lower_path["surcharge"]["ending_lower_nt"] == by_cost["extra_pair_cost"]["open_loss_nt"][0],
        "Cash path sum differs",
    )
    issuers = Counter(x.creator for x in attempted)
    days = Counter(x.day for x in attempted)
    hits = [x for x, label in zip(attempted, labels, strict=True) if label[2]]
    hit_issuers = Counter(x.creator for x in hits)
    stress = by_cost["base"]["open_loss_nt"][0]
    unknown = sum(label[6] for label in labels)
    return {
        "attempts": count,
        "hits": len(hits),
        "possible_hits": sum(label[3] for label in labels),
        "hit_issuers": len(hit_issuers),
        "most_hits_one_issuer": max(hit_issuers.values(), default=0),
        "max_hits_one_day": max(Counter(x.day for x in hits).values(), default=0),
        "issuers": len(issuers),
        "days": len(days),
        "highest_attempts_one_day": max(days.values(), default=0),
        "highest_attempts_one_issuer": max(issuers.values(), default=0),
        "refused": sum(label[7] for label in labels),
        "partial_refusal": sum(0 < q.misses < q.entries for q in outcomes),
        "unknown": unknown,
        "known": count - unknown,
        "uncertain_sign": sum(q.low is not None and q.low <= 0 < q.high for q in outcomes),
        "severe": sum(label[4] for label in labels),
        "possible_severe": sum(label[5] for label in labels),
        "evaluation_launches": n,
        "scoreable_launches": scoreable,
        "marked": marked,
        "mark_frac_scoreable": _ratio(marked, scoreable),
        "attempt_frac_all": _ratio(count, n),
        "attempt_frac_scoreable": _ratio(count, scoreable),
        "reason_counts": dict(sorted(Counter(c.reason for c in choices).items())),
        "budget_last_attempt_utc": iso(attempted[-1].decision) if attempted else None,
        "finite_bound_nanoton": by_cost["base"]["closed_nt"],
        "stress_nanoton": stress,
        "stress_nanoton_per_1000_launches": _ratio(1000 * stress, n),
        "by_cost": by_cost,
        "lower_cash_path": lower_path,
        "sensitivity": sensitivity,
    }


def evaluate(rows, age, mode):
    """Return policy metrics and one full-schedule reason per available held launch.

    `rows` supplies unique launch keys, Unix launch seconds, frozen period and
    creator, a predecision blocked flag and score, and the window's Result.
    Warmup rows supply rank history only. December inherits the full schedule.
    Cash is in nanoton. Any open outcome leaves realized bounds unavailable;
    open-loss bounds and paths are observable only under full-loss stress.
    """
    require(type(age) is int and age in AGES and mode in MODES, "Unsupported policy schedule")
    launches = _launches(rows, age)
    marked = _marks(launches, mode)
    post_warmup = [x for x in launches if x.period != policy.WARMUP]
    all_choices = _schedule(post_warmup, marked)
    choices = {
        "all": all_choices,
        "first_50": _schedule(post_warmup, marked, budget=BUDGET),
        "december": [c for c in all_choices if c.launch.period.startswith("dec")],
        "strict_slot": _schedule(post_warmup, marked, strict=True),
    }
    sensitivity = _sensitivity(all_choices, include_intervals=True)
    summary = {"age": age, "mode": mode}
    for label, scope in choices.items():
        report = sensitivity if label == "all" else _sensitivity(scope)
        summary[label] = _summary(scope, report)
    summary["filled_attempt_budget"] = summary["first_50"]["attempts"] == BUDGET
    summary["sensitivity"] = sensitivity
    summary["checks"] = signed.checks(summary, sensitivity)
    summary["passed_historical"] = all(summary["checks"].values())
    reasons = {x.key: "warmup" for x in launches if x.period == policy.WARMUP}
    reasons.update((c.launch.key, c.reason) for c in all_choices)
    return summary, reasons
