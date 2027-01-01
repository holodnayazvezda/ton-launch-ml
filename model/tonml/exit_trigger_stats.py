"""Execution and target differences against both fixed terminal clocks."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from . import exit_clock_stats as clocks
from . import exit_trigger as study
from . import return_dist_grid_execution_stats as cash
from .core import TON, require

dx = study.FORECAST
g = study.g
FIXED = ("early", "late")


def outcomes(cells):
    counts = {}
    for threshold in (-20, 0, 20):
        flags = [g.interval(q, TON, threshold) for q in cells]
        counts[str(threshold)] = [sum(x for x, _ in flags), sum(y for _, y in flags)]
    low, high = counts["20"]
    statuses = Counter(q.status for q in cells)
    return {
        "n": len(cells),
        "counts": counts,
        "yes20": low,
        "no20": len(cells) - high,
        "uncertain20": high - low,
        "status": {k: statuses[k] for k in g.STATUS if k != "unavailable"},
        "strict_nt": sum(q.low for q in cells if q.status == "strict"),
        "base": cash.amounts(cells, TON, g.COST, 0),
        "cost_stress": cash.amounts(cells, TON, dx.anchor.HIGH_COST, dx.anchor.MISS),
    }


def paired(rows, reference):
    gains = losses = less = more = 0
    early = Counter()
    left = []
    right = []
    for row in rows:
        a = row.outcome
        b = getattr(row, reference)
        y, u, _ = clocks.event(a)
        y0, u0, _ = clocks.event(b)
        gains += y > y0
        losses += y < y0
        less += u < u0
        more += u > u0
        if a.status != "unknown" and b.status != "unknown":
            left.append(a)
            right.append(b)
            if a.support == "uniform" and a.trigger == ("early" if reference == "early" else "wait"):
                early["same_clock"] += 1
                continue
            early["min_change"] += a.low - b.high
            early["max_change"] += a.high - b.low
    return {
        "gained_yes": gains,
        "lost_yes": losses,
        "less_uncertain": less,
        "more_uncertain": more,
        "paired_closed_n": len(left),
        "same_terminal_n": early["same_clock"],
        "trigger_nt": cash.amounts(left, TON, g.COST, 0)["closed_nt"],
        "fixed_nt": cash.amounts(right, TON, g.COST, 0)["closed_nt"],
        "delta_nt": [early["min_change"], early["max_change"]],
    }


def assess(rows):
    result = {name: outcomes([getattr(r, name) for r in rows]) for name in ("early", "late", "outcome")}
    q = [r.outcome for r in rows]
    split = [r for r in rows if r.outcome.trigger in ("both", "possible_both")]
    closed = [r for r in split if None not in (r.outcome.low, r.early.low, r.late.low)]
    envelope_width = sum(max(r.early.high, r.late.high) - min(r.early.low, r.late.low) for r in closed)
    conditional_width = sum(r.outcome.high - r.outcome.low for r in closed)
    require(conditional_width <= envelope_width, "More precise splitting widened unconditional hull")
    result["trigger"] = dict(Counter(r.trigger for r in q))
    result["prefix"] = dict(Counter(r.prefix for r in q))
    result["support"] = dict(Counter(r.support for r in q))
    result["splits"] = {
        "total": len(split),
        "comparable": len(closed),
        "fixed_hull_width_nt": envelope_width,
        "selected_width_nt": conditional_width,
        "tighter": sum(
            r.outcome.low > min(r.early.low, r.late.low)
            or r.outcome.high < max(r.early.high, r.late.high)
            for r in closed
        ),
    }
    result["paired"] = {name: paired(rows, name) for name in FIXED}
    certain = [r for r in rows if r.outcome.trigger == "early" and not r.outcome.misses]
    result["sure_early_after_lag"] = outcomes([r.outcome for r in certain])
    result["sure_early_if_waited"] = outcomes([r.late for r in certain])
    result["possible_refusal_n"] = sum(0 < r.misses < r.entries for r in q)
    return result


def block_ci(rows, periods):
    """Same paired fold-wise three-day resampling as the frozen fixed-clock comparison."""
    params = study.fixed.BOOTSTRAP
    length = params["block_days"] * 86400
    groups = defaultdict(lambda: defaultdict(lambda: [0] * 7))
    for r in rows:
        block = (r.t0 + g.rb.DECISION) // length
        sums = groups[periods[r.key]][block]
        sums[0] += 1
        trial = clocks.event(r.outcome)
        for t, tag in enumerate(FIXED):
            comp = clocks.event(getattr(r, tag))
            for j, (a, b) in enumerate(zip(trial, comp, strict=True)):
                sums[1 + t * 3 + j] += a - b
    folds = [tuple(blocks[k] for k in sorted(blocks)) for _, blocks in sorted(groups.items())]
    require(folds and all(folds), "Empty benchmark")
    values = [[] for _ in range(6)]
    rng = random.Random(params["seed"])
    for _ in range(params["draws"]):
        totals = [0] * 7
        for group in folds:
            for __ in group:
                sample = group[rng.randrange(len(group))]
                for pos, value in enumerate(sample):
                    totals[pos] += value
        for sequence, value in zip(values, totals[1:], strict=True):
            sequence.append(value / totals[0])
    low = round(params["draws"] * params["alpha"] / 2)
    result = {}
    for j, key in enumerate(FIXED):
        fields = {}
        for h, name in enumerate(clocks.INDICATORS):
            data = sorted(values[j * 3 + h])
            fields[name] = [data[low], data[-low - 1]]
        result[key] = fields
    return {"n_blocks": sum(len(b) for b in folds), "intervals": result}


def summary(rows, checks):
    index = {r.key: r for r in rows}
    groups = {"all": [r for r in rows if r.outcome.allowed], "held": [], "december": []}
    periods = {}
    for p in dx.A.prior.FOLDS:
        groups[p] = []
    for method in dx.METHODS:
        groups[method] = []
    for f in dx.forecasts():
        r = index[f.key]
        require(r.t0 == f.t0 and r.outcome.allowed, "Different forecast master or time")
        groups["held"].append(r)
        groups[f.period].append(r)
        periods[r.key] = f.period
        if f.period.startswith("dec"):
            groups["december"].append(r)
        for method in dx.METHODS:
            if getattr(f, method)[study.fixed.engine.ANCHOR] > 0:
                groups[method].append(r)
    for method in dx.METHODS:
        ordered = sorted(groups[method], key=lambda r: (r.t0, r.key))
        groups[method + "_fixed"] = clocks.schedule(ordered, study.LATE)
    primary = study.fixed.report("ordinary")
    by = {tag: assess(group) for tag, group in groups.items()}
    for tag, metrics in by.items():
        for key, t in zip(FIXED, (study.EARLY, study.LATE), strict=True):
            known = primary["by"][tag][str(t)]
            require(
                all(
                    known[p] == metrics[key][p]
                    for p in ("n", "status", "counts", "base", "strict_nt", "cost_stress")
                ),
                "Fixed clock monetary or event counts differ",
            )
    ci = block_ci(groups["held"], periods)
    require(ci["n_blocks"] == primary["paired_held"]["n_blocks"], "Changed time groups")
    criterion = ci["intervals"]["early"]["yes20"][0] > 0 and (
        by["held"]["outcome"]["uncertain20"] <= by["held"]["early"]["uncertain20"]
    )
    return {
        "plan": study.PLAN,
        "n": len(rows),
        "unavailable": len(rows) - len(groups["all"]),
        "execution_allowed": False,
        "conditional_payout": False,
        "checks": checks,
        "by": by,
        "paired_held": ci,
        "primary_joint_condition": criterion,
    }


def show(panel):
    print("Только TON. Проверка выхода на +120 с, отправка на +125 или +245 с.")
    print("Сценарий      Запуски    +20%     Неясно   Открыто    Сумма на конечных исходах, TON")
    for mode, name in (("early", "+125"), ("late", "+245"), ("outcome", "Условие")):
        row = panel[mode]
        low, high = row["base"]["closed_nt"]
        print(
            f"{name:12} {row['n']:8} {row['yes20']:7} {row['uncertain20']:10} {row['status']['unknown']:8}   "
            f"[{low / TON:10.3f}, {high / TON:10.3f}]"
        )
    print("Моментальная котировка и доставка денег после задержки могут отличаться.")
