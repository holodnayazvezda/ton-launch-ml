"""Verify and attribute historical signed policies for the 30-second TON clock."""

from __future__ import annotations

import argparse
import csv
import io
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

from . import lab_early_attribution as early
from . import lab_early_clock as clocks
from . import lab_early_fit as no_history
from . import lab_early_history as history
from . import lab_early_policy as rules
from . import lab_ordinal_policy as ordinal
from . import lab_policy_cash as cash
from . import lab_signed_value as signed
from .core import END, HOME, TON, digest, encode, iso, read, require, utc
from .exit_trigger_engine import Result
from .price_assess import unzip

BASE = HOME / "lab_early_signed_audit"
PLAN = "2e9e4ff6866c17f3c412621ff4f94743aaf43bd01b983d9d6f7f229482e94726"
AGE = 30
PROTECTED = utc("2026-12-28")
WINDOWS = ("all", "first_50", "december", "strict_slot")
MODES = {
    "history_signed": ("history", "signed", "signed", "signed_choice"),
    "market_signed": ("market", "signed", "signed", "signed_choice"),
    "history_rank": ("history", "signed", "signed_rank", "rank_choice"),
    "market_rank": ("market", "signed", "signed_rank", "rank_choice"),
    "market_growth": ("market", "network", "network", "network_choice"),
}


@dataclass(frozen=True)
class Launch:
    key: str
    t0: int
    creator: str
    period: str
    blocked: bool
    payments_used: bool
    conditional: Result
    ordinary: Result
    scores: dict
    choices: dict

    @property
    def day(self):
        return (self.t0 + AGE) // rules.policy.DAY * rules.policy.DAY


def _read_arm(module, pin, plan):
    seal = read(module.BASE / "seal.json", pin)
    report = read(module.BASE / "report.json", seal["report"])
    fits = read(module.BASE / "fits.json", seal["fits"])["30"]
    raw = unzip(module.BASE / "scores.csv.gz", 12_000_000)
    require(
        digest(module.__file__) == seal["code"]
        and module.PLAN == report["plan"] == seal["plan"] == digest(module.BASE / "plan.json")
        and report["policy"] == plan["pins"]["policy"]
        and report["labels"] == plan["pins"]["clock"]
        and report["historical_only"]
        and not (report["execution_allowed"] or seal["execution_allowed"])
        and sha256(raw).hexdigest() == seal["scores"],
        "Sealed score source changed",
    )
    table = {}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        if row["age"] != "30":
            continue
        meta = fits[row["period"]]["meta"]
        require(
            row["key"] not in table
            and int(row["latest"])
            == meta["latest"]
            <= int(row["cutoff"])
            == meta["cutoff"]
            <= int(row["t0"]),
            "Clock or score duplicate",
        )
        table[row["key"]] = row
    return report, table


def _read(plan):
    pins = plan["pins"]
    a, left = _read_arm(history, pins["history"], plan)
    b, right = _read_arm(no_history, pins["market_only"], plan)
    require(
        a["baseline"] == pins["market_only"]
        and digest(rules.__file__) == pins["policy"]
        and not plan["execution_allowed"]
        and left.keys() == right.keys(),
        "Changed common inputs",
    )
    expected = {"history": a["arms"]["30"]["decisions"], "market": b["arms"]["30"]["decisions"]}
    table, n, unavailable = [], 0, 0
    for row in clocks.load(expected=pins["clock"]):
        if row["period"] is None:
            continue
        n += 1
        key, t0, creator, period = (row[k] for k in ("key", "t0", "creator", "period"))
        require(t0 + END < PROTECTED, "Late outcome in held archive")
        conditional = clocks.trial(row, AGE, clocks.PAYOUT)
        ordinary = clocks.trial(row, AGE, clocks.ORDINARY)
        q = conditional.outcome
        require(q.allowed == (key in left), "Scope and selected label differ")
        if not q.allowed:
            unavailable += 1
            continue
        forecasts = {"history": left.pop(key), "market": right.pop(key)}
        for sample in forecasts.values():
            require(
                (int(sample["t0"]), sample["creator"], sample["period"]) == (t0, creator, period)
                and bool(int(sample["blocked"])) == conditional.early.blocked == conditional.late.blocked
                and int(sample["actual"]) == clocks.flag(q)
                and sample["status"] == q.status
                and _int_or_none(sample["low_nt"]) == q.low
                and _int_or_none(sample["high_nt"]) == q.high
                and int(sample["stress_nt"]) == signed.stress(q),
                "Serialized labels disagree with fixed outcomes",
            )
        require(
            row["payments_used"] or ordinary == conditional, "Payout dependence without evidence flag"
        )
        scores = {arm: float(forecasts[src][field]) for arm, (src, field, _, _) in MODES.items()}
        require(
            all(
                math.isfinite(s) and 0 <= s <= 1 and (not conditional.early.blocked or s == 0)
                for s in scores.values()
            ),
            "Invalid score",
        )
        choices = {arm: forecasts[src][reason] for arm, (src, _, _, reason) in MODES.items()}
        table.append(
            Launch(
                key,
                t0,
                creator,
                period,
                conditional.early.blocked,
                row["payments_used"],
                q,
                ordinary.outcome,
                scores,
                choices,
            )
        )
    require(
        not left and not right and n == clocks.N_TEST and len(table) + unavailable == n,
        "Incomplete held join",
    )
    return sorted(table, key=lambda x: (x.t0, x.key)), expected, unavailable


def _int_or_none(value):
    return int(value) if value else None


def _flags(rows, arm):
    """Rebuild the decision masks from scores available by that UTC midnight."""
    history = [(x.t0 + AGE, x.scores[arm]) for x in rows if not x.blocked]
    times = [t for t, _ in history]
    day, prior = None, []
    out = {}
    for x in rows:
        if arm.endswith("_signed"):
            out[x.key] = not x.blocked and x.scores[arm] > 0.5
            continue
        if day != x.day:
            day = x.day
            end = bisect_left(times, day)
            start = bisect_left(times, day - 14 * rules.policy.DAY, hi=end)
            if end - start < 100:
                start = max(0, end - 300)
            prior = sorted(p for _, p in history[start:end])
        score = x.scores[arm]
        rank = len(prior) - bisect_left(prior, score) + 1
        out[x.key] = (
            not x.blocked
            and (arm != "market_growth" or score >= 0.005)
            and 100 * rank <= 2 * (len(prior) + 1)
        )
    return out


def _replay(rows, arm, gates, *, limit=None, strict=False):
    chosen, seen_creators, reasons = [], set(), {}
    occupied_until, halt = -1, False
    for x in sorted(rows, key=lambda y: (y.t0, -y.scores[arm], y.key)):
        same_day = (x.creator, x.day)
        if x.period == rules.policy.WARMUP:
            reason = "warmup"
        elif not gates[x.key]:
            reason = "below_cutoff"
        elif halt:
            reason = "unresolved_halt"
        elif limit is not None and len(chosen) >= limit:
            reason = "budget"
        elif x.t0 + AGE <= occupied_until:
            reason = "occupied"
        elif same_day in seen_creators:
            reason = "issuer_limit"
        else:
            reason = "attempt"
            chosen.append(x)
            seen_creators.add(same_day)
            occupied_until = x.t0 + (END if strict else AGE + 185)
            halt = strict and x.conditional.status == "unknown"
        reasons[x.key] = reason
    return chosen, reasons


def _flow(rows, saved, arm):
    gates = _flags(rows, arm)
    all_picks, reasons = _replay(rows, arm, gates)
    require(all(reasons[x.key] == x.choices[arm] for x in rows), "An archived decision did not replay")
    return {
        window: _verify_archive(window, picks, saved[window])
        for window, picks in (
            ("all", all_picks),
            ("first_50", _replay(rows, arm, gates, limit=50)[0]),
            ("december", [x for x in all_picks if x.period.startswith("dec")]),
            ("strict_slot", _replay(rows, arm, gates, strict=True)[0]),
        )
    }


def _verify_archive(window, selected, report):
    evidence = _money([x.conditional for x in selected])
    require(
        all(
            evidence[k] == report[k]
            for k in ("attempts", "hits", "refused", "unknown", "severe", "by_cost")
        )
        and evidence["path"] == report["lower_cash_path"],
        f"Cash and path did not replay in {window}",
    )
    return selected


def _money(outcomes):
    allowed = [q for q in outcomes if q.allowed]
    records = early._outcomes(allowed)
    all_known = len(allowed) == len(outcomes) and not records["open"]
    costs = {
        "base": records["with_known_costs"],
        "refusal_only": cash.totals(allowed, refusal=signed.REFUSAL),
        "extra_pair_cost": records["with_extra_costs"],
    }
    absent = len(outcomes) - len(allowed)
    return {
        "attempts": len(outcomes),
        "available": len(allowed),
        "unavailable": absent,
        "hits": records["hits"],
        "refused": records["refused"],
        "unknown": records["open"],
        "severe": records["severe"],
        "status": records["status"],
        "by_cost": costs,
        "stress_lower_nt": records["stress_lower_nt"] if not absent else None,
        "open_component_nt": records["open_component_nt"],
        "complete_cash_nt": costs["extra_pair_cost"]["total_nt"] if all_known else None,
        "path": None
        if absent
        else {
            "base": rules.path_stats(rules._lower(q, rules.policy.COST, 0) for q in allowed),
            "surcharge": rules.path_stats(early._value(q) for q in allowed),
        },
    }


def _omit(selected, grouper):
    groups = defaultdict(list)
    for x in selected:
        groups[grouper(x)].append(x)
    if not groups:
        return None
    amounts = {g: sum(early._value(x.conditional) for x in rows) for g, rows in groups.items()}
    lead = min(groups, key=lambda key: (-amounts[key], key))
    return {
        "id": lead,
        "groups": len(groups),
        "positive_groups": sum(v > 0 for v in amounts.values()),
        "attempts_removed": len(groups[lead]),
        "hits_removed": sum(clocks.flag(x.conditional) for x in groups[lead]),
        "removed_nt": amounts[lead],
        "remaining_nt": sum(amounts.values()) - amounts[lead],
    }


def _summary(selected, calendar):
    conditional = _money([x.conditional for x in selected])
    ordinary = _money([x.ordinary for x in selected])
    weeks = defaultdict(list)
    dependence = Counter()
    for x in selected:
        weeks[early._week(x)].append(x.conditional)
        a, b = x.ordinary, x.conditional
        dependence["payments_used"] += int(x.payments_used)
        dependence["any_outcome_change"] += int(a != b)
        dependence["status_change"] += int(a.status != b.status)
        dependence["confirmed_hit_change"] += int(clocks.flag(a) != clocks.flag(b))
        dependence["bound_change"] += int((a.low, a.high) != (b.low, b.high))
    return {
        "conditional": conditional,
        "ordinary": ordinary,
        "pay_evidence": dict(dependence),
        "ordinary_to_conditional_stress_delta_nt": (
            conditional["stress_lower_nt"] - ordinary["stress_lower_nt"]
            if ordinary["stress_lower_nt"] is not None
            else None
        ),
        "first_attempt_utc": iso(selected[0].t0 + AGE) if selected else None,
        "last_attempt_utc": iso(selected[-1].t0 + AGE) if selected else None,
        "unique_issuers": len({x.creator for x in selected}),
        "hit_issuers": dict(Counter(x.creator for x in selected if clocks.flag(x.conditional))),
        "weekly": {
            week: {"scoreable": n, "selected": _money(weeks[week])} for week, n in calendar.items()
        },
        "drop_best_group": {
            "launch": _omit(selected, lambda x: x.key),
            "creator": _omit(selected, lambda x: x.creator),
            "utc_day": _omit(selected, lambda x: iso(x.day)[:10]),
            "utc_week": _omit(selected, early._week),
        },
    }


def _paired(held, left, right, *, with_intervals):
    a, b = ({x.key for x in picks} for picks in (left, right))
    groups = {
        label: _money([x.conditional for x in held if x.key in keys])
        for label, keys in (("shared", a & b), ("left_only", a - b), ("right_only", b - a))
    }
    delta = groups["left_only"]["stress_lower_nt"] - groups["right_only"]["stress_lower_nt"]
    out = {"groups": groups, "stress_delta_nt": delta}
    if with_intervals:
        points = [(x, early._value(x.conditional) * (int(x.key in a) - int(x.key in b))) for x in held]
        positive = [(x, early._value(x.conditional) * int(x.key in a)) for x in held]
        out["paired_stress_per_1000_nt"] = early._paired_intervals(points)
        out["left_absolute_stress_per_1000_nt"] = early._paired_intervals(positive)
        require(
            all(v["value_nt"] == delta for v in out["paired_stress_per_1000_nt"].values()),
            "Pair sum differs",
        )
    return out


def _signed_target(held):
    active = [x for x in held if not x.blocked]
    weights = [(x, min(TON, signed.stress(x.conditional))) for x in active]
    total = sum(abs(v) for _, v in weights)
    require(total > 0, "Empty financial target")
    return {
        "active_n": len(active),
        "positives": sum(v > 0 for _, v in weights),
        "absolute_weight_nt": total,
        "scores": {
            arm: {
                "weighted_log_loss": math.fsum(
                    abs(v) * ordinal.point_loss(x.scores[arm], v > 0) for x, v in weights
                )
                / total,
                "weighted_brier": math.fsum(abs(v) * (x.scores[arm] - (v > 0)) ** 2 for x, v in weights)
                / total,
                "confirmed20_ap": ordinal.independent_metrics(
                    [(x.scores[arm], clocks.flag(x.conditional)) for x in active]
                )["ap"],
            }
            for arm in ("history_signed", "market_signed")
        },
    }


def _calendar(rows):
    observed = [utc(early._week(x)) for x in rows]
    if not observed:
        return {}
    counts = Counter(
        {iso(day)[:10]: 0 for day in range(min(observed), max(observed) + 1, 7 * rules.policy.DAY)}
    )
    counts.update(early._week(x) for x in rows if not x.blocked)
    return counts


def compute(plan):
    rows, expected, unavailable = _read(plan)
    held = [x for x in rows if x.period != rules.policy.WARMUP]
    decisions = {arm: _flow(rows, expected[src][tag], arm) for arm, (src, _, tag, _) in MODES.items()}
    result = {}
    for window in WINDOWS:
        scoped = [x for x in held if x.period.startswith("dec")] if window == "december" else held
        calendar = _calendar(scoped)
        result[window] = {
            "available": len(scoped),
            "unblocked": sum(not x.blocked for x in scoped),
            "arms": {arm: _summary(book[window], calendar) for arm, book in decisions.items()},
            "abstain": _money([]),
            "matched": {
                f"history_vs_market_{tag}": _paired(
                    scoped,
                    decisions[f"history_{tag}"][window],
                    decisions[f"market_{tag}"][window],
                    with_intervals=window == "all",
                )
                for tag in ("signed", "rank")
            },
        }
    return {
        "plan": PLAN,
        "execution_allowed": False,
        "historical_only": True,
        "pins": plan["pins"],
        "age": AGE,
        "available_before_warmup_exclusion": len(rows),
        "unavailable": unavailable,
        "warmup": len(rows) - len(held),
        "last_maturity_utc": iso(max(x.t0 for x in rows) + END),
        "matched_forecasts": _signed_target(held),
        "windows": result,
    }


def deliver(*, build=False):
    plan = read(BASE / "plan.json", PLAN)
    report = compute(plan)
    raw = encode(report, pretty=True)
    seal = {
        "plan": PLAN,
        "report": sha256(raw).hexdigest(),
        "code": digest(__file__),
        "sources": plan["pins"],
        "execution_allowed": False,
    }
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
        (BASE / "report.json").write_bytes(raw)
        (BASE / "seal.json").write_bytes(encode(seal, pretty=True))
    require(
        read(BASE / "seal.json") == seal and (BASE / "report.json").read_bytes() == raw,
        "Saved audit differs",
    )
    print("seal", digest(BASE / "seal.json"))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    deliver(build=args.build)
