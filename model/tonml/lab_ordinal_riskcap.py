"""Audit a frozen severe-risk exclusion on historical ordinal attempt schedules."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from . import lab_ordinal_policy as ordinal
from .core import HOME, TON, digest, encode, iso, read, require

BASE = HOME / "lab_ordinal_riskcap"
PLAN = "75db8c0ec2d44c7a82ae92cb21d9e3877dcba7f7487b8a6a67c07957a4b6f200"
LEGACY = ordinal.legacy
SCHEDULE = LEGACY.base
CAP = 0.1
RISK = 4
ARMS = (*ordinal.ARMS, "ordinal_cap")
COSTS = dict(base=(SCHEDULE.COST, 0), surcharge=(SCHEDULE.COST + LEGACY.SURCHARGE, LEGACY.REFUSAL))


def design():
    plan = read(BASE / "plan.json", PLAN)
    require(
        plan["baseline"] == ordinal.MODEL.SEAL
        and plan["ordinal"] == digest(ordinal.ordinal.BASE / "seal.json")
        and plan["previous"] == digest(ordinal.BASE / "seal.json")
        and plan["cash_audit"] == digest(LEGACY.cash.BASE / "seal.json")
        and tuple(plan["arms"]) == ARMS
        and tuple(map(tuple, plan["budgets"])) == LEGACY.DENSITY
        and plan["candidate"]["field"] == "R1 down20_low"
        and SCHEDULE.benchmark.study.ENDPOINTS[RISK] == "down20_low"
        and plan["candidate"]["maximum"] == CAP
        and plan["candidate"]["inclusive"] is True
        and plan["execution_allowed"] is False
        and plan["network_requests"] == 0,
        "Risk-cap protocol differs from its fixed design",
    )
    return plan


def cap_gate(ranks):
    require(all(0 <= x.row.rates[RISK] <= 1 for x in ranks), "Invalid risk probability")
    return [replace(x, floor=x.floor and x.row.rates[RISK] <= CAP) for x in ranks]


def path_stats(values):
    cash = peak = drawdown = streak = longest = 0
    worst_streak = streak_cash = 0
    for lower in values:
        cash += lower
        peak = max(peak, cash)
        drawdown = max(drawdown, peak - cash)
        if lower < 0:
            streak += 1
            streak_cash += lower
            longest = max(longest, streak)
            worst_streak = min(worst_streak, streak_cash)
        else:
            streak = streak_cash = 0
    return dict(
        ending_lower_nt=cash,
        peak_to_trough_nt=drawdown,
        longest_strictly_negative_streak=longest,
        worst_consecutive_negative_nt=worst_streak,
    )


def summary(choices, labels):
    details = LEGACY.money(choices, labels)
    attempts = sorted((x.ranked for x in choices.values() if x.attempted), key=lambda x: x.decision)
    require(
        all(a.decision < b.decision for a, b in zip(attempts, attempts[1:])),
        "Cash path cannot have simultaneous positions",
    )
    outcomes = [labels[x.row.key].outcome for x in attempts]
    paths = {
        name: path_stats(LEGACY.after_cost(q, pair, refusal)[0][0] for q in outcomes)
        for name, (pair, refusal) in COSTS.items()
    }
    require(
        paths["base"]["ending_lower_nt"] == details["stress_nanoton"]
        and paths["surcharge"]["ending_lower_nt"]
        == details["by_cost"]["extra_pair_cost"]["open_loss_nt"][0],
        "Cash path and aggregate accounting disagree",
    )
    return dict(details=details, lower_cash_path=paths)


def severe_composition(ungated, labels, predictions):
    a, b = [ungated[name] for name in ordinal.ARMS]
    severe = []
    totals = Counter()
    for key, x in a.items():
        row = x.ranked.row
        y = b[key]
        if not row.actual[RISK] or not (x.attempted or y.attempted):
            continue
        membership = (
            "shared" if x.attempted and y.attempted else "R1_only" if x.attempted else "mix_only"
        )
        rec = labels[key]
        q = rec.outcome
        require(q.high is not None and q.high <= -TON // 5, "Suspicious severe label")
        totals[membership] += 1
        severe.append(
            dict(
                key=key,
                decision_utc=iso(x.ranked.decision),
                issuer=row.issuer,
                membership=membership,
                severe_probability_R1=row.rates[RISK],
                possible_severe_probability_R1=row.rates[RISK + 1],
                rejected_by_cap=row.rates[RISK] > CAP,
                predicted_growth_R1=predictions[key][0],
                predicted_growth_mix=predictions[key][3],
                reasons={"R1": x.reason, "ordinal_mix_25": y.reason},
                midnight_rank={
                    "R1": [x.ranked.prior_ge, x.ranked.history_n],
                    "ordinal_mix_25": [y.ranked.prior_ge, y.ranked.history_n],
                },
                final_status=q.status,
                exit_choice=q.trigger,
                entry_candidates=q.entries,
                refusal_branches=q.misses,
                conditional_prefix=q.prefix,
                support=q.support,
                snapshot_entry_visible=rec.early.visible,
                final_bounds_nt=[q.low, q.high],
                fixed_early_bounds_nt=[rec.early.low, rec.early.high],
                fixed_late_bounds_nt=[rec.late.low, rec.late.high],
            )
        )
    return dict(
        cases=severe,
        membership={k: totals[k] for k in ("shared", "R1_only", "mix_only")},
        caps_excluded=dict(Counter(x["membership"] for x in severe if x["rejected_by_cap"])),
    )


def compare_variants(rows, predictions, labels, previous):
    probabilities = {key: (p[0], p[3]) for key, p in predictions.items()}
    result = {}
    for pct, count in LEGACY.DENSITY:
        code = str(pct) + "pct"
        old = previous["cash_policy"][code]
        rankings = LEGACY.rankings(rows, probabilities, pct)
        ranked = {name: rankings[k] for name, k in zip(ordinal.ARMS, LEGACY.METHODS, strict=True)}
        ranked[ARMS[-1]] = cap_gate(ranked[ARMS[1]])
        removed = sum(
            x.mark and not y.mark for x, y in zip(ranked[ARMS[1]], ranked[ARMS[2]], strict=True)
        )
        chosen = {name: SCHEDULE.schedule(r, max_attempts=count) for name, r in ranked.items()}
        full = {name: SCHEDULE.schedule(r) for name, r in ranked.items()}
        fixed = {name: summary(items, labels) for name, items in chosen.items()}
        changes = {name: LEGACY.compare(chosen[name], chosen[ARMS[-1]], labels) for name in ordinal.ARMS}
        require(
            all(fixed[name]["details"] == old["attempts_after_budget"][name] for name in ordinal.ARMS),
            "Original two-arm controls changed",
        )
        ref, variant = (fixed[name] for name in ARMS[1:])
        checks = dict(
            matched=all(x["details"]["attempts"] == count for x in fixed.values()),
            fewer_severe=variant["details"]["severe"] < ref["details"]["severe"],
            no_fewer_up20=variant["details"]["hits"] >= ref["details"]["hits"],
            lower_cash_no_worse=all(
                variant["lower_cash_path"][k]["ending_lower_nt"]
                >= ref["lower_cash_path"][k]["ending_lower_nt"]
                for k in COSTS
            ),
            drawdown_no_worse=all(
                variant["lower_cash_path"][k]["peak_to_trough_nt"]
                <= ref["lower_cash_path"][k]["peak_to_trough_nt"]
                for k in COSTS
            ),
        )
        december = {
            name: summary(
                {key: x for key, x in selected.items() if x.ranked.decision >= ordinal.DEC}, labels
            )
            for name, selected in full.items()
        }
        episode = dict(
            target_pct=pct,
            budget=count,
            cap_filtered_original_marks=removed,
            fixed=fixed,
            full={name: summary(selected, labels) for name, selected in full.items()},
            december_unbounded_policy=december,
            paired_candidate_minus=changes,
            checks=checks,
            met_all_diagnostic_checks=all(checks.values()),
        )
        if pct == 2:
            episode["severe_attribution_original_50"] = severe_composition(chosen, labels, predictions)
        result[code] = episode
    return result


def deliver(path, *, publish=False):
    plan = design()
    old_seal = read(ordinal.BASE / "seal.json", plan["previous"])
    old_data = read(ordinal.BASE / "report.json", old_seal["report"])
    rows = SCHEDULE.benchmark.archive()
    ps, _, _, _ = ordinal.aligned(rows, plan)
    evidence = LEGACY.cash.connect(rows)
    report = dict(
        plan=PLAN,
        previous=plan["previous"],
        ordinal=plan["ordinal"],
        network_requests=0,
        execution_allowed=False,
        historical_only=True,
        cap=CAP,
        comparisons=compare_variants(rows, ps, evidence, old_data),
    )
    body = encode(report, pretty=True)
    seal = dict(
        plan=PLAN, report=sha256(body).hexdigest(), previous=plan["previous"], execution_allowed=False
    )
    if publish:
        path.mkdir(parents=True, exist_ok=True)
        for name, payload in (("report.json", body), ("seal.json", encode(seal, pretty=True))):
            with (path / name).open("xb") as file:
                file.write(payload)
    require(
        read(path / "seal.json") == seal and (path / "report.json").read_bytes() == body,
        "Risk audit changed",
    )
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    cli.add_argument("--out", type=Path, default=BASE)
    args = cli.parse_args()
    doc = deliver(args.out, publish=args.build)
    for k, episode in doc["comparisons"].items():
        print(k, episode["checks"], episode["cap_filtered_original_marks"])
        for name in ARMS:
            row = episode["fixed"][name]
            print(
                name,
                row["details"]["attempts"],
                row["details"]["hits"],
                row["details"]["severe"],
                row["lower_cash_path"]["base"],
            )


if __name__ == "__main__":
    main()
