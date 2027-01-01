"""Equal-budget one-slot selection with archived R1 and Legacy-support probabilities."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import NamedTuple

from . import lab_policy as base
from . import lab_policy_cash as cash
from . import lab_support_blend as blend
from .core import HOME, TON, digest, encode, iso, read, require
from .price_assess import unzip

BASE = HOME / "lab_legacy_policy"
PLAN = "89dadd061c1906bb262dbb21000d27057fd73fd46451fc8ef7131432314b2e55"
METHODS = ("R1", "support_blend")
DENSITY = ((2, 50), (1, 25))
SURCHARGE = 10_000_000
REFUSAL = 388_735


class Execution(NamedTuple):
    row: base.benchmark.study.Observation
    day: int
    selected: bool


def design():
    p = read(BASE / "plan.json", PLAN)
    require(
        p["schema"] == "ton-lab-legacy-policy-1"
        and p["execution_allowed"] is False
        and p["conditional_only"] is True
        and p["baseline"] == base.trigger.SEAL
        and p["legacy"] == digest(blend.BASE / "seal.json")
        and p["cash_audit"] == digest(cash.BASE / "seal.json")
        and tuple(p["arms"]) == METHODS
        and p["schedule"]
        == dict(
            warmup=base.WARMUP,
            prior_days=base.TRAIL,
            prior_floor=base.PRIOR_FLOOR,
            prior_fallback_n=base.FALLBACK,
            min_p_up20=base.GROWTH_FLOOR,
            max_issuer_per_utc_decision_day=1,
            max_concurrent=1,
            experiments=[dict(pct=f, fixed_budget=n) for f, n in DENSITY],
        ),
        "Wrong matched-budget protocol",
    )
    return p


def forecasts(rows, pin):
    seal = read(blend.BASE / "seal.json", pin)
    require(
        seal["baseline"] == base.trigger.SEAL
        and seal["plan"] == blend.PLAN
        and seal["execution_allowed"] is False,
        "Wrong Legacy forecasts",
    )
    raw = unzip(blend.BASE / "scores.csv.gz", 15_000_000)
    require(sha256(raw).hexdigest() == seal["scores"], "Legacy score archive changed")
    by = {}
    for item, x in zip(csv.DictReader(io.StringIO(raw.decode())), rows, strict=True):
        p = float(item["support_blend_up20_low"])
        require(
            item["key"] == x.key
            and int(item["t0"]) == x.time
            and item["period"] == x.period
            and item["creator"] == x.issuer
            and int(item["observed"]) == x.actual[2]
            and int(item["latest_available"]) <= int(item["cutoff"]) <= x.time
            and float(item["tree_up20_low"]) == x.rates[2]
            and 0 <= p <= 1
            and (not x.blocked or p == x.rates[2]),
            "Changed launch, maturity or sealed OOT prediction",
        )
        by[x.key] = (x.rates[2], p)
    require(len(by) == len(rows) == 9886, "Incomplete OOT probability panel")
    return by


def rankings(rows, scores, pct):
    """Freeze each arm's empirical rank at midnight before evaluating the day's cases."""
    require(pct in (1, 2), "Rank level is outside the plan")
    ordered = sorted(rows, key=lambda a: (a.time, a.key))
    past = [(x.time + base.AGE_DECISION, scores[x.key]) for x in ordered if not x.blocked]
    times = [t for t, _ in past]
    output = {k: [] for k in METHODS}
    latest_day = None
    for row in ordered:
        t = row.time + base.AGE_DECISION
        day = (t // base.DAY) * base.DAY
        if day != latest_day:
            hi = bisect_left(times, day)
            lo = bisect_left(times, day - base.TRAIL * base.DAY, hi=hi)
            if hi - lo < base.PRIOR_FLOOR:
                lo = max(0, hi - base.FALLBACK)
            reference = [sorted(p[j] for _, p in past[lo:hi]) for j in range(len(METHODS))]
            latest_day = day
        if row.period == base.WARMUP:
            continue
        for tag, ref, p in zip(METHODS, reference, scores[row.key], strict=True):
            n = len(ref)
            ge = n - bisect_left(ref, p)
            cut = (ge + 1) * 100 <= pct * (n + 1)
            output[tag].append(base.Ranked(row, t, day, n, ge, p, cut, p >= base.GROWTH_FLOOR))
    return output


def rows_for(choices):
    return [Execution(x.ranked.row, x.ranked.day, x.attempted) for x in choices.values()]


def money(choices, labels):
    selected = [v for v in rows_for(choices) if v.selected]
    outcomes = [labels[v.row.key].outcome for v in selected]
    doc = base.summary(list(choices.values()))
    costs = dict(
        base=cash.totals(outcomes),
        refusal_only=cash.totals(outcomes, refusal=REFUSAL),
        extra_pair_cost=cash.totals(outcomes, pair=base.COST + SURCHARGE, refusal=REFUSAL),
    )
    require(
        costs["base"]["closed_nt"] == doc["finite_bound_nanoton"]
        and costs["base"]["open_loss_nt"][0] == doc["stress_nanoton"],
        "Cash estimates diverged",
    )
    date = iso(max(v.row.time + base.AGE_DECISION for v in selected)) if selected else None
    doc.update(
        by_cost=costs,
        budget_last_attempt_utc=date,
        partial_refusal=sum(0 < q.misses < q.entries for q in outcomes),
        highest_attempts_one_day=max(Counter(v.day for v in selected).values(), default=0),
        highest_attempts_one_issuer=max(Counter(v.row.issuer for v in selected).values(), default=0),
    )
    return doc


def after_cost(q, pair, refusal):
    doc = cash.totals([q], pair=pair, refusal=refusal)
    return tuple(doc["open_loss_nt"]), doc["open_n"] == 0


def paired(primary, alternative, label, *, pair=base.COST, refusal=0):
    require(set(primary) == set(alternative), "Unpaired decision population")
    groups = defaultdict(lambda: [0, 0])
    cuts = {k: Counter() for k in ("day", "issuer", "launch")}
    edges = [0, 0]
    partial = [0, 0]
    open_exclusive = 0
    both = 0
    side_totals = [0, 0]
    best = [None, None]
    for key, item in primary.items():
        other = alternative[key]
        a, b = item.attempted, other.attempted
        record = item.ranked
        require(record.row == other.ranked.row, "Changed outcome")
        q = label[key].outcome
        (lo, hi), finite = after_cost(q, pair, refusal) if (a or b) else ((0, 0), True)
        d = (b - a) * lo
        bucket = groups[record.day // (3 * base.DAY)]
        bucket[0] += 1
        bucket[1] += d
        cuts["day"][record.day] += d
        cuts["issuer"][record.row.issuer] += d
        cuts["launch"][key] += d
        if a and b:
            both += 1
        elif a or b:
            contribution = (-hi, -lo) if a else (lo, hi)
            for i, v in enumerate(contribution):
                edges[i] += v
                if finite:
                    partial[i] += v
            open_exclusive += int(not finite)
        for i, yes in enumerate((a, b)):
            if yes:
                side_totals[i] += lo
                best[i] = lo if best[i] is None else max(best[i], lo)
    blocks = [groups[k] for k in sorted(groups)]
    rng = Random(28122026)
    samples = []
    for _ in range(2000):
        batch = rng.choices(blocks, k=len(blocks))
        samples.append(1000 * sum(v for _, v in batch) / sum(n for n, _ in batch))
    samples.sort()
    full = side_totals[1] - side_totals[0]
    require(full == sum(v for _, v in blocks), "Paired loss accounting changed")
    return dict(
        stress_delta_nt=full,
        bootstrap=dict(
            blocks=len(blocks),
            units="nanoton_per_1000_launches",
            value=1000 * full / len(primary),
            q025=samples[49],
            q975=samples[1949],
        ),
        shared_attempts=both,
        unresolved_exclusive=open_exclusive,
        finite_only_paired_interval_nt=partial,
        all_paired_interval_nt=edges if not open_exclusive else None,
        paired_interval_all_open_fully_lost_nt=edges,
        exclude_one={
            k: dict(
                min_delta_nt=full - max(values.values()),
                max_delta_nt=full - min(values.values()),
                groups=len(values),
            )
            for k, values in cuts.items()
        },
        each_side_without_best_nt=[v - (h or 0) for v, h in zip(side_totals, best, strict=True)],
    )


def compare(no, yes, labels):
    return dict(
        base=paired(no, yes, labels),
        extra_cost=paired(no, yes, labels, pair=base.COST + SURCHARGE, refusal=REFUSAL),
    )


def match_budget(ranked, n):
    choices = {k: base.schedule(ranked[k], max_attempts=n) for k in METHODS}
    achieved = {k: sum(x.attempted for x in v.values()) for k, v in choices.items()}
    return choices, all(v == n for v in achieved.values())


def study():
    p = design()
    rows = base.benchmark.archive()
    scores = forecasts(rows, p["legacy"])
    labels = cash.connect(rows)
    results = {}
    ledgers = {}
    reference = base.rankings(rows)["growth"]
    for pct, n in DENSITY:
        ranks = rankings(rows, scores, pct)
        if pct == 2:
            require(ranks["R1"] == reference, "Original 2% growth benchmark changed")
        full = {k: base.schedule(ranks[k]) for k in METHODS}
        bounded, matched = match_budget(ranks, n)
        whole = {k: money(v, labels) for k, v in full.items()}
        fixed = {k: money(v, labels) for k, v in bounded.items()}
        base_ref, alternative = (fixed[k] for k in METHODS)
        dfs = compare(*[bounded[k] for k in METHODS], labels)
        d = (dfs["base"], dfs["extra_cost"])
        check = {
            "matched": matched,
            "bootstrap_lower_above_zero": d[0]["bootstrap"]["q025"] > 0,
            "positive_stress_difference": all(v["stress_delta_nt"] > 0 for v in d),
            "positive_after_exclusions": all(
                v["min_delta_nt"] > 0 for p in d for v in p["exclude_one"].values()
            ),
            "no_fewer_up20": alternative["hits"] >= base_ref["hits"],
            "no_more_severe": alternative["severe"] <= base_ref["severe"],
        }
        code = str(pct) + "pct"
        ledgers[code] = (full, bounded)
        results[code] = dict(
            target_pct=pct,
            fixed_budget=n,
            budget_matched=matched,
            gate=check,
            passed_historical=all(check.values()),
            all_utc_period=whole,
            fixed_attempts=fixed,
            fixed_paired=dfs,
            all_paired=compare(*[full[k] for k in METHODS], labels),
            december_full={
                k: base.summary([x for x in v.values() if x.ranked.row.period.startswith("dec")])
                for k, v in full.items()
            },
        )
    return dict(
        plan=PLAN,
        source=p["legacy"],
        baseline=base.trigger.SEAL,
        n=len(rows),
        warmup=sum(x.period == base.WARMUP for x in rows),
        execution_allowed=False,
        conditional_only=True,
        historical_only=True,
        comparisons=results,
    ), ledgers


def ledger(ledgers):
    buf = io.StringIO(newline="")
    o = csv.writer(buf, lineterminator="\n")
    o.writerow(
        [
            "cutoff",
            "key",
            "t0",
            "period",
            "issuer",
            "class",
            "low_nanoton",
            "high_nanoton",
            *(
                m + "_" + col
                for m in METHODS
                for col in ("score", "history_n", "prior_ge", "decision_full", "decision_budget")
            ),
        ]
    )
    for key, (full, bounded) in ledgers.items():
        for item, record in full["R1"].items():
            x = record.ranked.row
            o.writerow(
                [
                    key,
                    item,
                    x.time,
                    x.period,
                    x.issuer,
                    x.outcome,
                    x.low,
                    x.high,
                    *(
                        v
                        for k in METHODS
                        for v in (*base.decision(full[k][item]), bounded[k][item].reason)
                    ),
                ]
            )
    return buf.getvalue().encode()


def deliver(root, *, build=False):
    report, runs = study()
    raw = ledger(runs)
    seal = dict(
        plan=PLAN,
        source=report["source"],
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
        and unzip(root / "scores.csv.gz", 14_000_000) == raw,
        "The transfer policy replay differs from saved evidence",
    )
    return report


def show(r):
    for k, data in r["comparisons"].items():
        print(k, "matched", data["budget_matched"], "passed", data["passed_historical"])
        for section in ("all_utc_period", "fixed_attempts"):
            for name, m in data[section].items():
                lo, hi = m["finite_bound_nanoton"]
                print(
                    section,
                    name,
                    "marks",
                    m["marked"],
                    "attempts",
                    m["attempts"],
                    "hits",
                    m["hits"],
                    "severe",
                    m["severe"],
                    "refused",
                    m["refused"],
                    "unknown",
                    m["unknown"],
                    "finite bounds TON",
                    [round(lo / TON, 6), round(hi / TON, 6)],
                    "low stress",
                    round(m["stress_nanoton"] / TON, 6),
                )
        normal = data["fixed_paired"]["base"]
        costs = data["fixed_paired"]["extra_cost"]
        print(
            "Fixed Δ TON",
            normal["stress_delta_nt"] / TON,
            "+0.01 TON cost",
            costs["stress_delta_nt"] / TON,
        )
        print("Tail behavior", data["gate"])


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
