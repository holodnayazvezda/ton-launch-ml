"""Ordinary-exit scenario on top of the unchanged depth estimate, no new model fit."""

import math

from ton_v2 import release
from tonml.core import read, require

from . import anchor_view, cash_curve
from .sources import HOME

OUT = HOME / "bounded15"
METHOD = "ad8a6566d90b69c433f8d7f561eee1107cbc0af42e578c8921b8870495d5d307"
PLAN = "0acb0218438cc9dcf802616ae9b5e99c1ca193f5dcea26f2db9673a69359b555"


def load():
    method = read(OUT / "operator.json", METHOD)
    plan = read(OUT / "design.json", PLAN)
    require(
        method["design"] == PLAN
        and plan["depth"] == anchor_view.PIN
        and not method["promotion"]
        and not method["execution_allowed"]
        and method["time_ns"] < plan["future"]["start"] * 10**9,
        "Bounded scenario changed",
    )
    return method["time_ns"]


def integral(column, p):
    """Integral of the quantile function, constant extrapolation at either end."""
    if p <= 0.0:
        return p * column.x[0]
    if p >= column.mass:
        return column.total + (p - column.mass) * column.x[-1]
    return column.integral(p)[0]


def _edge_mass(columns, shift, low, limit, unresolved):
    """Use exact weighted lengths for a near-tie at q10, q50 or q90.

    Each represented CDF value is a binary fraction. Denominators are powers
    of two, so accumulating areas over unique integer supports is exact up to
    the one final division. Ordinary comparisons use the same binary64 ranks
    as the other portable quantiles.
    """
    top, den = float(unresolved).as_integer_ratio()
    top *= limit - low
    for col in columns:
        right = limit
        for x in reversed(col.x):
            if x >= right:
                continue
            num, divisor = col.cdf(x, shift).as_integer_ratio()
            if divisor > den:
                top *= divisor // den
                den = divisor
            top += num * (den // divisor) * (right - x)
            right = x
    return top / (den * (limit - low))


def project(columns, shift, limit, depth, base):
    size = base["stake_nanoton"]
    low = -size - cash_curve.COST
    require(
        low < limit <= -cash_curve.MISS and math.isfinite(shift), "Bounded interval"
    )
    # Q_shift(q)=Q(q+shift) with constant extrapolation at the two endpoints.
    # Integrate only that part of each cell lying strictly between low and limit.
    moved = []
    to_left = []
    narrow = 10 * (limit - low) < size
    for c in columns:
        require(c.x[0] > low, "Unexpected ordinary bottom")
        u = c.cdf(limit - 1, shift)
        if u > 0:
            moved.append(u)
            if narrow:
                continue
            payout = integral(c, shift + u) - integral(c, shift)
            left = (limit * u - payout) / (limit - low)
            require(-1e-10 <= left <= u + 1e-10, "Out-of-range projection")
            to_left.append(max(0.0, min(u, left)))
    total = math.fsum(moved)
    bottom = base["p_writeoff"] + math.fsum(to_left)
    require(
        0 <= bottom <= 1 + 1e-10 and bottom <= base["p_writeoff"] + total + 1e-10,
        "Projected mass",
    )
    if (narrow and total) or any(abs(bottom - q) <= 1e-11 for q in (0.1, 0.5, 0.9)):
        bottom = _edge_mass(columns, shift, low, limit, base["p_writeoff"])
    require(
        0 <= bottom <= min(1.0, base["p_writeoff"] + total) + 1e-10,
        "Out-of-range exact mass",
    )
    bottom = min(1.0, bottom)
    risk = bottom if 5 * limit > -size else base["p_loss20"]
    initial = depth["quantiles_nanoton"]
    q = [
        low if rank <= bottom else max(limit, x)
        for rank, x in zip((0.1, 0.5, 0.9), initial, strict=True)
    ]
    goal = size * base["net_target_bps"] // 10000
    reach = 1 - bottom if low < goal <= limit else depth["p_reach_net"]
    require(
        q == sorted(q) and 0 <= risk <= 1 + 1e-12 and 0 <= reach <= 1,
        "Invalid scenario",
    )
    return {
        "lower_nt": limit,
        "quantiles_nanoton": q,
        "incompatible_quantiles": [
            label
            for label, x in zip(("q10", "q50", "q90"), initial, strict=True)
            if low < x < limit
        ],
        "p_reach_net": reach,
        "p_loss20": risk,
        "mass_at_minimum": bottom,
        "moved_mass": total,
        "conditional_on_ordinary_exit": True,
        "execution_allowed": False,
        "used_in_policy": False,
    }


def attach(bundle, time_ns, row):
    cash = row["cash15"]
    cash["bounded_method"] = METHOD
    cash["bounded_precedes_launch"] = time_ns < row["t0"] * 10**9
    for k, item in cash["by_nanoton"].items():
        if not item or not item.get("depth"):
            continue
        depth = item["depth"]
        depth["ordinary_exit"] = None
        scenario = item.get("curve_scenario")
        if scenario is None:
            continue
        law = [row["profiles"][k]["events"][e] for e in release.core.EVENTS]
        cols = bundle[0][k].build(cash["fee_bps"], depth["bucket"], law, item)
        depth["ordinary_exit"] = project(
            cols, depth["shift"], scenario["lower_nt"], depth, item
        )


def describe(meta):
    rows = []
    for k, v in meta["by_nanoton"].items():
        q = v and v.get("depth")
        case = q and q.get("ordinary_exit")
        if not case:
            continue
        amount = int(k)
        level = meta["net_target_bps"] * amount // 10000
        if not case["incompatible_quantiles"] and not (
            -amount - cash_curve.COST < level < case["lower_nt"]
        ):
            continue
        labels = ", ".join(case["incompatible_quantiles"]) or "порог"
        vals = " / ".join(f"{z / amount:+.2%}" for z in case["quantiles_nanoton"])
        reach = f"{case['p_reach_net']:.2%}" if v["training_hits"] else "—"
        rows.append(
            f"{amount / 1e9:g} TON · {labels} · q10/q50/q90 {vals} · риск от 20% {case['p_loss20']:.2%} · P(цель) {reach}"
        )
    if rows:
        yield "При выходе на той же кривой указанные ниже уровни попали в недостижимый промежуток. Отдельный сценарий с учётом границы даёт следующие оценки."
        yield from rows
        yield "При переносе веса на границу риск может измениться. Доля полной потери в этом сценарии отличается от вероятности неопределённой выплаты."


REPORT = "b5d8737d3ba4e5a6235170a8d0da8dd26eb356bc927dc4c3cfcb0c5d91107a3e"


def report():
    load()
    doc = read(OUT / "report.json", REPORT)
    require(
        doc["model"] == METHOD
        and not doc["execution_allowed"]
        and not doc["promotion"],
        "Wrong operator",
    )
    return doc


def overview(doc):
    yield "При выходе на той же кривой часть выплат между полным списанием и обычной продажей недостижима."
    for slot in ("rolling", "late"):
        row = doc[slot]["all"]
        a = row["arms"]
        depth, bounded = a["depth"], a["bounded"]
        risk = bounded["loss_brier"] / depth["loss_brier"] - 1
        yield f"{row['n']} запусков · профили с несовместимым квантилем {depth['invalid_profiles']} → {bounded['invalid_profiles']} из {row['profiles']}. CRPS {depth['crps']:.6f} → {bounded['crps']:.6f}. Ошибка риска потери от 20% {risk:+.2%}."
    yield "Поправка для обычного выхода сохраняет среднее и распределение положительных выплат. Вероятность списания в основном расчёте не меняется."
