"""Reconcile R1 cash bounds, then test selection by closed, non-refused outcomes."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
from pathlib import Path

from . import envelope_latency as latency
from . import exit_trigger_payout as payout
from . import lab_policy as base
from . import lab_policy_common as common
from .core import HOME, TON, digest, encode, iso, read, require
from .price_assess import unzip

BASE = HOME / "lab_policy_cash"
PLAN = "b415060ba4331c7118f3b30f273a6188e2f7c81e2deab34d182088e24d675114"
CHARGE = 10_000_000
REFUSAL = 388_735
LIMIT = 0.15
HIT = 200_000_000
METHOD = "known_entry"


def plan():
    x = read(BASE / "plan.json", PLAN)
    require(
        x["schema"] == "ton-lab-policy-cash-1"
        and x["conditional_only"] is True
        and x["execution_allowed"] is False
        and x["model_sha256"] == base.trigger.SEAL
        and x["records_sha256"] == base.trigger.release()[1]["scores"]
        and x["outcomes_sha256"] == payout.SEAL
        and x["candidate"]["risk_limit"] == LIMIT
        and x["policy_seals"] == [digest(base.BASE / "seal.json"), digest(common.BASE / "seal.json")]
        and x["costs"]
        == dict(
            primary_roundtrip_nanoton=base.COST,
            higher_roundtrip_nanoton=CHARGE,
            higher_refusal_nanoton=REFUSAL,
        ),
        "Cash audit inputs changed",
    )
    return x


def endpoints(outcome):
    """Integer audit independent of the model's categorization tables."""
    lower, upper = outcome.low, outcome.high
    if outcome.status == "miss":
        require(lower == upper == 0 and outcome.misses == outcome.entries, "Inconsistent refusal")
        return (0, 0, 0, 0, 0, 0, 0, 1)
    if outcome.status == "unknown":
        require(
            lower is upper is None and outcome.misses < outcome.entries, "Unexpected unbounded quote"
        )
        return (0, 1, 0, 1, 0, 1, 1, 0)
    require(
        type(lower) is int
        and type(upper) is int
        and lower <= upper
        and (outcome.status == "bounded" or outcome.status == "strict" and lower == upper)
        and outcome.misses < outcome.entries
        and (not outcome.misses or lower <= 0 <= upper),
        "Invalid finite quote",
    )
    return tuple(
        map(
            int,
            (
                lower > 0,
                upper > 0,
                lower >= HIT,
                upper >= HIT,
                upper <= -HIT,
                lower <= -HIT,
                False,
                False,
            ),
        )
    )


def connect(rows):
    matches = {r.key: r for r in payout.rows()}
    by = {}
    for signal in rows:
        rec = matches[signal.key]
        q = rec.outcome
        require(
            rec.t0 == signal.time
            and q.allowed
            and q.low == signal.low
            and q.high == signal.high
            and endpoints(q) == signal.actual
            and rec.early.visible is not None
            and rec.late.visible == rec.early.visible,
            "Cash bound or classification changed",
        )
        by[signal.key] = rec
    return by


def totals(outcomes, *, pair=base.COST, refusal=0):
    a = b = open_count = 0
    for q in outcomes:
        # Keep supported fills and full refusals separate under changed fees.
        if q.status == "unknown":
            open_count += 1
        elif q.status == "miss":
            a -= refusal
            b -= refusal
        else:
            adjustment = pair - base.COST
            low = q.low - adjustment
            high = q.high - adjustment
            if q.misses:
                low = min(low, -refusal)
                high = max(high, -refusal)
            a += low
            b += high
    stress = open_count * (TON + pair)
    return dict(
        closed_nt=[a, b],
        open_n=open_count,
        total_nt=None if open_count else [a, b],
        open_loss_nt=[a - stress, b - stress],
    )


def partition(q):
    if q.status in ("unknown", "miss"):
        return q.status
    if q.high < 0:
        return "all_loss"
    if q.low < 0:
        return "some_loss"
    if q.low == 0 and q.high == 0:
        return "zero"
    if q.low >= HIT:
        return "all_up20"
    return "nonnegative_below_lower20"


def audit(rows, labels):
    marked = [labels[x.key] for x in rows]
    outcomes = [r.outcome for r in marked]
    diagnostics = {}
    stages = Counter()
    for flag in payout.g.STATUS:
        if flag != "unavailable":
            stages[flag] = sum(q.status == flag for q in outcomes)
    counts = Counter(partition(q) for q in outcomes)
    components = {k: totals(q for q in outcomes if partition(q) == k) for k in sorted(counts)}
    export = totals(outcomes)
    higher = totals(outcomes, pair=CHARGE, refusal=REFUSAL)
    stress_parts = {k: v["open_loss_nt"][0] for k, v in components.items()}
    require(sum(stress_parts.values()) == export["open_loss_nt"][0], "Cash decomposition did not add up")
    jointly_possible = sum(0 < q.misses < q.entries for q in outcomes)
    for visibility in (True, False):
        subset = [(a, b) for a, b in zip(rows, marked, strict=True) if b.early.visible == visibility]
        diagnostics["within_cap_at_decision" if visibility else "outside_cap_at_decision"] = {
            "n": len(subset),
            "complete_refusal": sum(x.outcome.status == "miss" for _, x in subset),
            "partial_refusal": sum(0 < x.outcome.misses < x.outcome.entries for _, x in subset),
            "unknown": sum(x.outcome.status == "unknown" for _, x in subset),
            "expected_complete_refusal": math.fsum(a.rates[7] for a, _ in subset),
            "expected_unknown": math.fsum(a.rates[6] for a, _ in subset),
        }
    sure = [q for q in outcomes if q.trigger == "early" and not q.misses]
    sure_lag = dict(
        n=len(sure),
        unknown=sum(q.status == "unknown" for q in sure),
        entirely_below20=sum(q.high is not None and q.high < HIT for q in sure),
        crossing20=sum(q.low is not None and q.low < HIT <= q.high for q in sure),
        entirely_at_or_above20=sum(q.low is not None and q.low >= HIT for q in sure),
    )
    require(sum(v for k, v in sure_lag.items() if k != "n") == len(sure), "Lost terminal state")
    return dict(
        n=len(rows),
        observed_stages=dict(stages),
        partition_counts=dict(counts),
        cash=export,
        higher_cost=higher,
        higher_stress_delta_nt=higher["open_loss_nt"][0] - export["open_loss_nt"][0],
        all_lower_stress_parts_nt=stress_parts,
        partial_refusal=jointly_possible,
        miss_expected=math.fsum(r.rates[7] for r in rows),
        unknown_expected=math.fsum(r.rates[6] for r in rows),
        hit_expected=math.fsum(r.rates[2] for r in rows),
        hit=sum(r.actual[2] for r in rows),
        execution_from_minute_quote=diagnostics,
        trigger_to_planned_exit=sure_lag,
    )


def delayed_proxy(rows, subsets):
    seal = read(latency.BASE / "seal.json", latency.SEAL)
    path = latency.BASE / "clocks.csv"
    require(digest(path) == seal["ledger"], "Changed delay archive")
    by = {x.key: x for x in rows}
    ledger = {}
    for r in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))):
        key = sha256(r["jetton"].upper().encode()).hexdigest()
        if key not in by or (r["entry"], r["exit"]) not in (("65", "245"), ("70", "245")):
            continue
        require(
            r["utc"] == iso(by[key].time) and r["period"] == by[key].period, "Mismatched timing proxy"
        )
        age = int(r["entry"])
        key_age = (key, age)
        require(key_age not in ledger, "Duplicate proxy chronology")
        ledger[key_age] = r
    result = {}
    for name, keys in subsets.items():
        pairs = [(ledger[k, 65], ledger[k, 70]) for k in keys if (k, 65) in ledger and (k, 70) in ledger]
        both = [(a, b) for a, b in pairs if a["adverse_nt"] and b["adverse_nt"]]
        result[name] = dict(
            original_n=len(keys),
            paired_proxy=len(pairs),
            finite_adverse_pairs=len(both),
            starts_with_refusal=sum(a["status"] == "miss" for a, b in pairs),
            delayed_refusal=sum(b["status"] == "miss" for a, b in pairs),
            nominal_to_delayed_adverse_nt=sum(
                int(b["adverse_nt"]) - int(a["adverse_nt"]) for a, b in both
            ),
        )
    return dict(
        source=latency.SEAL,
        description="Other Envelope policy, fixed +245, conditional historical replay only. Descriptive intersection with selected R1, no independent live receipt or candidate label.",
        audit=result,
    )


def score(row):
    up, unknown, miss = row.rates[2], row.rates[6], row.rates[7]
    budget = unknown + miss
    return (
        up / (1 - budget)
        if not row.blocked and budget <= LIMIT and up >= base.GROWTH_FLOOR
        else -math.inf
    )


def ranking(rows):
    times, past = [], []
    for row in sorted(rows, key=lambda x: (x.time, x.key)):
        if not row.blocked:
            times.append(row.time + base.AGE_DECISION)
            past.append(score(row))
    output = []
    current_day = None
    for row in sorted(rows, key=lambda x: (x.time, x.key)):
        t = row.time + base.AGE_DECISION
        day = (t // base.DAY) * base.DAY
        if current_day != day:
            stop = bisect_left(times, day)
            start = bisect_left(times, day - base.TRAIL * base.DAY, hi=stop)
            if stop - start < base.PRIOR_FLOOR:
                start = max(0, stop - base.FALLBACK)
            reference = sorted(past[start:stop])
            current_day = day
        if row.period == base.WARMUP:
            continue
        val = score(row)
        f = math.isfinite(val)
        k = len(reference) - bisect_left(reference, val) if f else len(reference)
        b = f and base.TAIL_DENOMINATOR * (k + 1) <= len(reference) + 1
        output.append(base.Ranked(row, t, day, len(reference), k, val if f else -1.0, b, f))
    return output


def audited_selection(choices):
    return [v.ranked.row for v in choices.values() if v.attempted]


def simulate(rows, previous, labels):
    first = base.rankings(rows)["growth"]
    baseline = base.schedule(first)
    require(baseline == previous["growth"], "Original growth rule changed")
    second = ranking(rows)
    candidate = base.schedule(second)
    paired = base.pair(baseline, candidate)
    draws = base.compare(paired)
    scored = {"growth": baseline, METHOD: candidate}
    dec = {
        k: base.summary([x for x in v.values() if x.ranked.row.period.startswith("dec")])
        for k, v in scored.items()
    }
    f, g = (
        base.schedule(first, max_attempts=base.FIXED_BUDGET),
        base.schedule(second, max_attempts=base.FIXED_BUDGET),
    )
    fs, gs = (base.summary(list(a.values())) for a in (f, g))
    totals = {k: base.summary(list(v.values())) for k, v in scored.items()}
    mark_ratio = totals[METHOD]["marked"] / totals["growth"]["marked"]
    attempt_ratio = totals[METHOD]["attempts"] / totals["growth"]["attempts"]
    checks = dict(
        chronological_bootstrap=draws["q025"] > 0,
        budget_match_50=fs["attempts"] == gs["attempts"] == 50,
        comparable_full_coverage=0.8 <= mark_ratio <= 1.2 and 0.8 <= attempt_ratio <= 1.2,
        budget_hits=gs["hits"] >= fs["hits"],
        budget_severe=gs["severe"] <= fs["severe"],
        december_stress=dec[METHOD]["stress_nanoton"] >= dec["growth"]["stress_nanoton"],
        leave_one_day=draws["min_without_day"] > 0,
        leave_one_issuer=draws["min_without_issuer"] > 0,
    )
    sets = {k: audited_selection(v) for k, v in scored.items()}
    return (
        dict(
            choices=totals,
            budget_50=dict(growth=fs, known_entry=gs),
            budget_last_decision_utc={
                k: iso(max(x.ranked.decision for x in choices.values() if x.attempted))
                for k, choices in zip(("growth", METHOD), (f, g), strict=True)
            },
            paired=draws,
            stress_vs_refusal_cost_difference_nt=totals[METHOD]["stress_with_refusal_cost_nanoton"]
            - totals["growth"]["stress_with_refusal_cost_nanoton"],
            dec=dec,
            mark_ratio=mark_ratio,
            attempt_ratio=attempt_ratio,
            checks=checks,
            passed_historical=all(checks.values()),
            late_uncertainty={
                k: base.summary(list(base.schedule(v, release_age=base.END, stop_unknown=True).values()))
                for k, v in (("growth", first), (METHOD, second))
            },
            audits={k: audit(v, labels) for k, v in sets.items()},
        ),
        sets,
        scored,
    )


def compute():
    design = plan()
    rows = base.benchmark.archive()
    labels = connect(rows)
    all_cash = audit(rows, labels)
    stored = payout.report()["by"]["held"]
    require(
        all_cash["cash"] == stored["outcome"]["base"]
        and all_cash["higher_cost"] == stored["outcome"]["cost_stress"]
        and all_cash["observed_stages"] == stored["outcome"]["status"]
        and all_cash["trigger_to_planned_exit"]["n"] == stored["sure_early_after_lag"]["n"]
        and all_cash["trigger_to_planned_exit"]["entirely_at_or_above20"]
        == stored["sure_early_after_lag"]["yes20"],
        "Independent exact reconciliation failed",
    )
    cold = [x for x in rows if x.period != base.WARMUP]
    prior_doc, prior = base.experiment(rows)
    shared_doc, shared = base.experiment(rows, plan=common.PLAN, common_support=True)
    require(
        prior_doc == read(base.BASE / "report.json")
        and prior_doc["pooled"]["growth"] == shared_doc["pooled"]["growth"],
        "Changed earlier results",
    )
    candidate, selections, choices = simulate(rows, prior, labels)
    selections.update(
        held=rows,
        earlier_risk=audited_selection(prior["growth_risk"]),
        common_risk=audited_selection(shared["growth_risk"]),
    )
    grids = [(0, 0.01), (0.01, 0.05), (0.05, 0.10), (0.10, 1.01)]
    report = dict(
        plan=PLAN,
        model=base.trigger.SEAL,
        execution_allowed=False,
        conditional_only=True,
        historical_only=True,
        sources=dict(policy_seals=design["policy_seals"], payout=payout.SEAL),
        held=all_cash,
        after_warmup=audit(cold, labels),
        score_bands={
            f"{lo:.2f}..{hi:.2f}": audit([r for r in cold if lo <= r.rates[2] < hi], labels)
            for lo, hi in grids
        },
        selected_previous={k: audit(selections[k], labels) for k in ("earlier_risk", "common_risk")},
        fixed_clock_delay_proxy=delayed_proxy(
            rows, {k: sorted(r.key for r in v) for k, v in selections.items()}
        ),
        entry_candidate=candidate,
    )
    return report, choices


def table(choices):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "key",
            "t0",
            "period",
            "creator",
            "class",
            "low_nanoton",
            "high_nanoton",
            *(k + "_" + s for k in choices for s in ("score", "history_n", "prior_ge", "decision")),
        ]
    )
    for key, base_row in choices["growth"].items():
        x = base_row.ranked.row
        writer.writerow(
            [
                key,
                x.time,
                x.period,
                x.issuer,
                x.outcome,
                x.low,
                x.high,
                *(v for values in choices.values() for v in base.decision(values[key])),
            ]
        )
    return stream.getvalue().encode()


def deliver(root, *, build=False):
    report, choices = compute()
    raw = table(choices)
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
        "The cash audit differs from saved evidence",
    )
    return report


def show(r):
    for name in ("held", "after_warmup"):
        d = r[name]
        print(name, d["n"], d["observed_stages"], d["cash"], d["trigger_to_planned_exit"])
    for name, bin_data in r["score_bands"].items():
        print(name, bin_data["n"], bin_data["hit"], bin_data["observed_stages"])
    for section in ("choices", "budget_50", "dec"):
        for tag, x in r["entry_candidate"][section].items():
            print(
                section,
                tag,
                x["attempts"],
                x["hits"],
                x["severe"],
                x["refused"],
                x["unknown"],
                round(x["stress_nanoton"] / TON, 6),
            )
    print("gate", r["entry_candidate"]["checks"])
    print("delay proxy", r["fixed_clock_delay_proxy"]["audit"])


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
