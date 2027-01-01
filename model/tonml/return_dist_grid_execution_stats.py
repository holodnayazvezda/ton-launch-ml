"""Descriptive cross-studies only. A timing rank is a possibility, never an independent sample."""

from __future__ import annotations

from collections import defaultdict
from math import fsum
from typing import NamedTuple

from . import return_dist_grid_execution as study
from . import return_dist_grid_execution_check as check
from .core import TON, require

g = study.g


class Trial(NamedTuple):
    r: study.Forecast
    nominal_fill: bool
    mark: int | None
    original: g.Cell
    refined: g.Cell

    @property
    def t0(self):
        return self.r.t0

    @property
    def key(self):
        return self.r.key


def trial_grid(records):
    """Match by master hash and UTC timestamp. Preserve all eligible unknown and rejected cases."""
    by_key = {r.key: r for r in records}
    matrix = [[] for _ in study.TAG]
    for (a, t, old), (master, stamp, fresh), s in zip(
        g.rows(), study.refined.rows(), g.surface.j.o.c.rows(), strict=True
    ):
        require((a, t) == (master, stamp) == (s["jetton"], s["t0"]), "Grid identity changed")
        row = by_key.pop(study.A.checksum(a), None)
        if row is None:
            continue
        require(row.t0 == t, "Forecast activation shifted")
        study.refined.engine.validate(old, fresh)
        for k, (mark, o, q) in enumerate(zip(check.nominal(s), old, fresh, strict=True)):
            require(
                o.allowed == q.allowed == (mark is not None) == (row.half[k] is not None),
                "Decision eligibility changed",
            )
            if mark is not None:
                matrix[k].append(Trial(row, *mark, o, q))
    require(not by_key and sum(len(q) for q in matrix) == study.CELLS, "Incomplete grid")
    for group in matrix:
        group.sort(key=lambda trial: (trial.t0, trial.key))
    return matrix


def delta(point, q):
    """Tight endpoint differences versus zero. The first pair remains finite on unknown cash."""
    if q.status == "unknown":
        return -abs(point), abs(point), None, None
    require(q.allowed, "Ineligible prediction")
    # |point - y| - |y| is monotone in y for fixed point. The squared difference is affine.
    a, b = (abs(point - y) - abs(y) for y in (q.low, q.high))
    lo, hi = (point * (point - 2 * y) for y in (q.low, q.high))
    return min(a, b), max(a, b), min(lo, hi), max(lo, hi)


def errors(rows, k, method, law):
    size = study.TAG[k][0]
    a = b = c = d = count = 0
    for item in rows:
        point = round(size * getattr(item.r, method)[k])
        lo, hi, s, t = delta(point, getattr(item, law))
        a += lo
        b += hi
        if s is not None:
            c += s
            d += t
            count += 1
    return dict(n=len(rows), mae_delta_sum_nt=[a, b], closed_n=count, squared_delta_sum_nt2=[c, d])


def shifted(cell, pair, miss):
    """Shift filled and unfilled alternatives separately. Never shrink mixed cases by a cost change."""
    require(cell.allowed and pair >= g.COST and miss >= 0, "Unregistered charge")
    if cell.status == "unknown":
        return None
    if cell.status == "miss":
        return -miss, -miss
    change = pair - g.COST
    a, b = cell.low - change, cell.high - change
    if cell.misses:
        a, b = min(a, -miss), max(b, -miss)
    return a, b


def amounts(cells, size, pair, miss):
    lo = hi = missing = 0
    for cell in cells:
        bounds = shifted(cell, pair, miss)
        if bounds is None:
            missing += 1
        else:
            lo += bounds[0]
            hi += bounds[1]
    stress = missing * (size + pair)
    return dict(
        open_n=missing,
        closed_nt=[lo, hi],
        total_nt=None if missing else [lo, hi],
        open_loss_nt=[lo - stress, hi - stress],
    )


def side(rows, k, method, law):
    size = study.TAG[k][0]
    cells = [getattr(x, law) for x in rows]
    outcomes = {
        key: sum(c.status == key for c in cells) for key in ("strict", "miss", "bounded", "unknown")
    }
    require(sum(outcomes.values()) == len(rows), "Missing admissible status")
    counts = {}
    for x in (0, 20):
        indicators = [g.interval(c, size, x) for c in cells]
        counts[str(x)] = [sum(l for l, _ in indicators), sum(u for _, u in indicators)]
    return dict(
        status=outcomes,
        mixed=sum(bool(c.misses) and c.status == "bounded" for c in cells),
        strict_nt=sum(c.low for c in cells if c.status == "strict"),
        counts=counts,
        errors=errors(rows, k, method, law),
        base=amounts(cells, size, g.COST, 0),
        charged=amounts(cells, size, g.COST, study.anchor.MISS),
        higher=amounts(cells, size, study.anchor.HIGH_COST, 0),
        both=amounts(cells, size, study.anchor.HIGH_COST, study.anchor.MISS),
    )


def static(rows):
    n = sum(v.mark is None for v in rows)
    value = sum(v.mark or 0 for v in rows)
    return dict(
        n=len(rows),
        entries=sum(v.nominal_fill for v in rows),
        unpriced=n,
        priced_nt=value,
        total_nt=None if n else value,
    )


def compact(rows, size):
    return dict(
        n=len(rows), nominal=static(rows), refined=amounts((x.refined for x in rows), size, g.COST, 0)
    )


def admit(rows, single):
    return study.anchor.schedule(rows) if single else rows


def exclusion(candidates, selected, name, size, single):
    """Remove the largest known static contributor before any new slot assignment."""
    totals = defaultdict(int)
    for row in selected:
        if row.mark is not None:
            totals[getattr(row.r, name)] += row.mark
    if not totals:
        return None
    drop = min(totals, key=lambda k: (-totals[k], k))
    permitted = [row for row in candidates if getattr(row.r, name) != drop]
    revised = admit(permitted, single)
    return dict(
        omitted_n=len(candidates) - len(permitted),
        omitted_selected_nt=totals[drop],
        remaining=compact(revised, size),
    )


def stream(candidates, k, method, single):
    size = study.TAG[k][0]
    selected = admit(candidates, single)
    marks = static(selected)
    quota = round(size * fsum(getattr(x.r, method)[k] for x in selected))
    halt = next((i + 1 for i, x in enumerate(selected) if x.refined.status == "unknown"), len(selected))
    parts = {
        name: compact([x for x in selected if x.r.period == name], size) for name in study.A.prior.FOLDS
    }
    require(sum(v["n"] for v in parts.values()) == len(selected), "Undeclared validation period")
    parts["december"] = compact([x for x in selected if x.r.period.startswith("dec")], size)
    drop = {tag: exclusion(candidates, selected, tag, size, single) for tag in ("key", "day", "issuer")}
    return dict(
        n=len(selected),
        skipped=len(candidates) - len(selected),
        predicted_nt=quota,
        nominal=marks,
        original=side(selected, k, method, "original"),
        refined=side(selected, k, method, "refined"),
        periods=parts,
        excluding=drop,
        halt_first_open=compact(selected[:halt], size),
    )


def paired(before, after, size):
    """Donor minus half. Common positions cancel only under identical per-token economics."""
    earlier = {t.key for t in before}
    later = {t.key for t in after}
    require(len(earlier) == len(before) and len(later) == len(after), "Repeated position")
    additions = compact([x for x in after if x.key not in earlier], size)
    removed = compact([x for x in before if x.key not in later], size)

    def subtract(field):
        a = additions["refined"][field]
        b = removed["refined"][field]
        return None if a is None or b is None else [a[0] - b[1], a[1] - b[0]]

    p = additions["nominal"]["total_nt"]
    q = removed["nominal"]["total_nt"]
    return dict(
        common=len(earlier & later),
        added=additions,
        removed=removed,
        nominal_delta_nt=None if p is None or q is None else p - q,
        delta_nt=subtract("total_nt"),
        open_loss_delta_nt=subtract("open_loss_nt"),
    )


def group(rows, k):
    size, cap = study.TAG[k]
    result = dict(n=len(rows), size_nt=size, cap_bps=cap)
    streams = {}
    for method in study.METHODS:
        positive = [t for t in rows if getattr(t.r, method)[k] > 0]
        streams[method] = positive
        result[method] = dict(
            errors={law: errors(rows, k, method, law) for law in ("original", "refined")},
            **{slot: stream(positive, k, method, slot == "one") for slot in study.CAPACITY},
        )
    result["paired"] = {
        slot: paired(admit(streams["half"], slot == "one"), admit(streams["donor"], slot == "one"), size)
        for slot in study.CAPACITY
    }
    return result


def summary(records):
    matrix = trial_grid(records)
    table = {
        f"{z}_{b}": group(group_rows, k)
        for k, ((z, b), group_rows) in enumerate(zip(study.TAG, matrix, strict=True))
    }
    a = table[f"{TON}_500"]
    for method, n, one, nominal, opened, refined in (
        ("half", 583, 467, 22864332272, 79, 57),
        ("donor", 598, 480, 23884272568, 82, 60),
    ):
        item = a[method]["all"]
        require(
            item["n"] == n
            and a[method]["one"]["n"] == one
            and item["nominal"]["total_nt"] == nominal
            and item["original"]["base"]["open_n"] == opened
            and item["refined"]["base"]["open_n"] == refined,
            "Unmatched earlier +5% anchor",
        )
    return dict(
        plan=study.PLAN,
        means=study.MEANS,
        refined=study.refined.SEAL,
        n=study.N,
        eligible=study.CELLS,
        by=table,
        execution_allowed=False,
    )


def show(doc, method, slots):
    print("Только TON. Условное среднее выше нуля.", method, slots)
    print("Исходы сценария по уточнённой кривой. Это не доходность кошелька.")
    print("  TON   Лимит Решений  Цена*   Известно   Интервал на известных     Открыто")
    for size, cap in study.TAG:
        item = doc["by"][f"{size}_{cap}"][method][slots]
        v = item["refined"]["base"]
        q = item["nominal"]["total_nt"]
        quote = f"{q / TON:8.3f}" if q is not None else "      н/д"
        a, b = v["closed_nt"]
        print(
            f"{size / TON:5g}  {cap / 100:5g}% {item['n']:6d} {quote} {item['n'] - v['open_n']:6d} "
            f"  [{a / TON:10.3f}, {b / TON:10.3f}]   {v['open_n']:6d}"
        )
    print("* Статическая сумма в TON, если доступны все котировки. Данные разных строк не суммируются.")
