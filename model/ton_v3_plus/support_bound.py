"""Ordinary-curve constraints on conditional proceeds. No promise of a fill or a payout."""

from __future__ import annotations

from research.ton_v3_plus_curve import hurdle
from tonml.core import require

from . import cash_curve


def snapshot(prefix):
    s = hurdle.snapshot(prefix)
    if s.graduated:
        return None
    return [
        s.alpha,
        s.beta,
        s.on_sell_supply,
        s.raising_funds,
        s.base_fee_bps,
        s.supply,
        s.raised,
    ]


def minimum(state, stake):
    a, b, cap, goal, fee, s, r = state
    require(
        all(type(v) is int for v in state)
        and type(stake) is int
        and stake in hurdle.STAKES
        and 0 <= s < cap < a
        and 0 <= r < goal
        and b > 0
        and 0 <= fee < 10_000
        and (a - s) * (b + r) >= a * b,
        "Unsupported curve",
    )
    return hurdle.ceildiv(stake * 10000 * (a - s), 10500 * (b + r))


def lower(state, stake):
    if state is None:
        return None
    m = minimum(state, stake)
    a, b, cap, _, fee, s, r = state
    if not 0 < m <= cap:
        return None
    # Conditional on still holding all h tokens (h>=m) at redemption:
    # U+h <= alpha, V >= ceil(XY/U) and U<=alpha-m. The product XY cannot
    # decrease on ordinary integer buy and sell steps. No rounding up fees.
    v_min = max(b, hurdle.ceildiv((a - s) * (b + r), a - m))
    gross = v_min * m // a
    net = gross * 10000 // (10000 + fee) - stake - cash_curve.COST
    require(-stake - cash_curve.COST <= net < 0, "Bad bound")
    return min(-cash_curve.MISS, net)


def static_stress(state, stake):
    """What other sale after a static entry would suffice for a stressed loss?"""
    bound = lower(state, stake)
    if bound is None:
        return None
    a, b, cap, goal, fee, s, r = state
    x, y = a - s, b + r
    credit = stake * 10000 // (10000 + fee)
    h = x * credit // (y + credit)
    if h < minimum(state, stake):
        return {"lower_nt": bound, "status": "static_entry_miss"}
    if h + s >= cap or r + credit >= goal:
        return {"lower_nt": bound, "status": "near_completion"}
    u, v = x - h, y + credit

    def sell(n):
        after = v - v * n // (u + n)
        gross = after * h // (u + n + h)
        return gross * 10000 // (10000 + fee) - stake - cash_curve.COST

    base = sell(0)
    worst = sell(s)
    require(bound <= worst <= base < 0, "Unsupported payout")
    threshold = None
    if 5 * worst <= -stake:
        left, right = -1, s
        while right - left > 1:
            mid = (left + right) // 2
            if 5 * sell(mid) <= -stake:
                right = mid
            else:
                left = mid
        require(
            5 * sell(right) <= -stake and (right == 0 or 5 * sell(right - 1) > -stake),
            "Threshold not minimal",
        )
        threshold = right
    return {
        "lower_nt": bound,
        "status": "ordinary",
        "flat_nt": base,
        "exit_all_nt": worst,
        "threshold_units": threshold,
        "supply_units": s,
        "sale_fraction": (threshold / s if s else 0.0)
        if threshold is not None
        else None,
    }
