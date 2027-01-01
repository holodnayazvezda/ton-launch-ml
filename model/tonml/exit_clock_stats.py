"""Per-launch signs, matched horizons and UTC-block intervals. No trade decision from outcomes."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from . import exit_clock as study
from . import return_dist_grid_execution_stats as cash
from .core import TON, require

g, dx = study.g, study.dx
THRESHOLD = TON // 5
INDICATORS = ("yes20", "uncertain20", "open")


def compare(primary, alternative):
    for a, b in zip(primary, alternative, strict=True):
        require(a[:4] == b[:4], "Settlement changed launch identity or entry rank count")
        for p, q in zip(a.cells, b.cells, strict=True):
            if p.status != "unknown":
                require(p == q, "Payment changed an already known result")
            else:
                require(
                    q[1:5] == p[1:5] and q.misses >= p.misses and q.open_ranks <= p.open_ranks,
                    "Payment changed entry constraints or lost evidence",
                )


def schedule(ordered, expiry):
    """Reserve through the chosen exit second, even for an eventual refusal."""
    require(expiry in study.EXITS, "Unknown exit")
    selected = []
    free = 0
    for item in ordered:
        if item.t0 + g.rb.DECISION >= free:
            selected.append(item)
            free = item.t0 + expiry + 1
    return selected


def event(q):
    low, high = g.interval(q, TON, 20)
    return low, high - low, int(q.status == "unknown")


def population(rows, k):
    cells = [r.cells[k] for r in rows]
    status = Counter(q.status for q in cells)
    counts = {}
    for threshold in (-20, 0, 20):
        markers = [g.interval(q, TON, threshold) for q in cells]
        counts[str(threshold)] = [sum(l for l, _ in markers), sum(u for _, u in markers)]
    lo, hi = counts["20"]
    groups = {
        "yes": lo,
        "no": len(rows) - hi,
        "uncertain": hi - lo,
        "ambiguous": hi - lo - status["unknown"],
        "open": status["unknown"],
    }
    require(
        groups["ambiguous"] >= 0 and sum(status.values()) == len(rows) and not status["unavailable"],
        "Wrong outcome group",
    )
    active = [q for q in cells if q.status in ("strict", "bounded")]
    return {
        "n": len(rows),
        "status": {k: status[k] for k in g.STATUS if k != "unavailable"},
        "target": groups,
        "counts": counts,
        "entry_tied": sum(r.entry_ranks > 1 for r in rows),
        "exit_tied": sum(r.cells[k].ranks > r.entry_ranks for r in rows),
        "mixed": sum(q.status == "bounded" and q.misses > 0 for q in cells),
        "visible": sum(q.visible for q in cells),
        "price_blocked": sum(q.blocked for q in cells),
        "ceiling_below_20": sum(r.ceiling_nt < THRESHOLD for r in rows),
        "ordinary_blocked": sum(r.ceiling_nt < THRESHOLD or r.cells[k].blocked for r in rows),
        "strict_nt": sum(q.low for q in cells if q.status == "strict"),
        "width_nt": sum(q.high - q.low for q in active),
        "base": cash.amounts(cells, TON, g.COST, 0),
        "cost_stress": cash.amounts(cells, TON, dx.anchor.HIGH_COST, dx.anchor.MISS),
    }


def matched(rows, k):
    gains = losses = less = more = 0
    earlier = []
    reference = []
    for row in rows:
        a, b = row.cells[k], row.cells[-1]
        y, u, _ = event(a)
        y0, u0, _ = event(b)
        gains += y > y0
        losses += y < y0
        less += u < u0
        more += u > u0
        if a.status != "unknown" and b.status != "unknown":
            earlier.append(a)
            reference.append(b)
    a = cash.amounts(earlier, TON, g.COST, 0)["closed_nt"]
    b = cash.amounts(reference, TON, g.COST, 0)["closed_nt"]
    difference = [a[0] - b[1], a[1] - b[0]] if k != len(study.EXITS) - 1 else [0, 0]
    return {
        "gained_yes": gains,
        "lost_yes": losses,
        "less_uncertain": less,
        "more_uncertain": more,
        "paired_closed_n": len(earlier),
        "earlier_nt": a,
        "reference_nt": b,
        "paired_delta_nt": difference,
    }


def block_ci(rows, periods):
    """Resample whole three-day UTC decision blocks within each historical fold. Same draws per clock."""
    params = study.BOOTSTRAP
    days = params["block_days"] * 86400
    ncols = len(INDICATORS) * (len(study.EXITS) - 1)
    groups = defaultdict(lambda: defaultdict(lambda: [0] * (ncols + 1)))
    for r in rows:
        block = (r.t0 + g.rb.DECISION) // days
        sums = groups[periods[r.key]][block]
        sums[0] += 1
        ref = event(r.cells[-1])
        for j, q in enumerate(r.cells[:-1]):
            for h, (x, y) in enumerate(zip(event(q), ref, strict=True)):
                sums[1 + j * len(ref) + h] += x - y
    folds = [tuple(blocks[key] for key in sorted(blocks)) for _, blocks in sorted(groups.items())]
    require(folds and all(folds), "Empty bootstrap")
    rng = random.Random(params["seed"])
    values = [[] for _ in range(ncols)]
    for _ in range(params["draws"]):
        totals = [0] * (ncols + 1)
        for group in folds:
            for __ in group:
                sample = group[rng.randrange(len(group))]
                for pos, value in enumerate(sample):
                    totals[pos] += value
        for seq, number in zip(values, totals[1:], strict=True):
            seq.append(number / totals[0])
    low = round(params["draws"] * params["alpha"] / 2)
    result = {}
    for j, t in enumerate(study.EXITS[:-1]):
        block = {}
        for h, name in enumerate(INDICATORS):
            data = sorted(values[j * len(INDICATORS) + h])
            block[name] = [data[low], data[-low - 1]]
        result[str(t)] = block
    return {
        "strata": {k: len(v) for k, v in sorted(groups.items())},
        "n_blocks": sum(len(b) for b in folds),
        "intervals": result,
    }


def summary(rows, law, checks):
    by_key = {r.key: r for r in rows}
    require(len(by_key) == g.N and set(checks) == {str(t) for t in study.EXITS}, "Incomplete clock data")
    selected = [r for r in rows if r.cells[-1].allowed]
    forecasts = dx.forecasts()
    held = []
    periods = {}
    stock = {m: [] for m in dx.METHODS}
    for forecast in forecasts:
        r = by_key[forecast.key]
        require(forecast.t0 == r.t0 and r.cells[-1].allowed, "Unmatched historical hold")
        periods[r.key] = forecast.period
        held.append(r)
        for method in dx.METHODS:
            if getattr(forecast, method)[study.engine.ANCHOR] > 0:
                stock[method].append(r)
    require(
        len(selected) == 14315 and len(held) == dx.N and set(periods.values()) == set(dx.A.prior.FOLDS),
        "Changed launch population",
    )
    panels = {
        "all": selected,
        "held": held,
        "december": [r for r in held if periods[r.key].startswith("dec")],
    }
    for period in dx.A.prior.FOLDS:
        panels[period] = [r for r in held if periods[r.key] == period]
    for method in dx.METHODS:
        ordered = sorted(stock[method], key=lambda r: (r.t0, r.key))
        panels[method] = ordered
        panels[method + "_fixed"] = schedule(ordered, g.rb.EXIT)
    results = {}
    stress = dx.report() if law == "ordinary" else study.dpg.report()
    for tag, group in panels.items():
        results[tag] = {}
        for k, expiry in enumerate(study.EXITS):
            item = population(group, k)
            item["matched"] = matched(group, k)
            results[tag][str(expiry)] = item
    for method in dx.METHODS:
        results[method + "_one"] = {
            str(expiry): population(schedule(panels[method], expiry), k)
            for k, expiry in enumerate(study.EXITS)
        }
        for slot, tag in (("all", method), ("one", method + "_fixed")):
            prior = stress["by"][f"{TON}_500"][method][slot]
            side = prior["refined" if law == "ordinary" else "conditional"]
            control = results[tag][str(g.rb.EXIT)]
            require(
                control["n"] == prior["n"]
                and control["status"] == side["status"]
                and control["base"] == side["base"]
                and control["counts"]["20"] == side["counts"]["20"],
                "Changed +245 execution controls",
            )
    ci = block_ci(held, periods)
    target = results["held"][str(study.PRIMARY)]["target"]
    ref = results["held"][str(g.rb.EXIT)]["target"]
    decision = (
        ci["intervals"][str(study.PRIMARY)]["yes20"][0] > 0 and target["uncertain"] <= ref["uncertain"]
    )
    return {
        "plan": study.PLAN,
        "law": law,
        "conditional_only": law == "payout",
        "execution_allowed": False,
        "adaptive_exit": False,
        "n": len(rows),
        "unavailable": len(rows) - len(selected),
        "checks": checks,
        "by": results,
        "paired_held": ci,
        "primary_joint_condition": decision,
    }


def show(doc, part):
    require(part in doc["by"], "Unknown cohort")
    if doc["conditional_only"]:
        print("Условная проверка с выплатами. Доставка выручки не подтверждена.")
    else:
        print("Исходные заявки. Условные результаты на кривой, без реальных торгов.")
    print("1 TON · +5% · +65 секунд · фиксированный полный выход")
    print("Выход Всего  +20 точно  +20 неясно   Открыто    Сумма на конечных исходах, TON")
    for t in study.EXITS:
        r = doc["by"][part][str(t)]
        a, b = r["base"]["closed_nt"]
        print(
            f"+{t:<4} {r['n']:5} {r['target']['yes']:10} {r['target']['uncertain']:11} "
            f"{r['target']['open']:9}   [{a / TON:10.3f}, {b / TON:10.3f}]"
        )
