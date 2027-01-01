"""Optional ordinary profit marginal with two fixed point estimates."""

from __future__ import annotations

import math

from tonml.core import require

from . import economics as e
from . import heads
from . import market as m

EPS = 1e-10


def limits(cash, tail, amount):
    require(amount in m.SIZES and 0 < tail < 1 and math.isfinite(cash), "Invalid point")
    # Conditional means in [L,-.2], (-.2,0], (0,1].
    low_return = -1 - e.COST / amount
    lower = max(0.0, cash + 0.2 * tail)
    upper = min(1 - tail, (cash + 0.2 - (0.2 + low_return) * tail) * 5)
    return lower, upper


def terms(v, p, cash, tail, j):
    amount = m.SIZES[j]
    fee = e.COST / amount
    gain = v[5] + v[6]
    return (
        1.0,
        float(j == 0),
        fee * 5,
        math.log(amount / 1e9),
        math.tanh(6 * cash),
        math.tanh(25 * (cash + fee)),
        m.clamp(m.log_odds(p) / 4.0, -2.0, 2.0),
        m.clamp(m.log_odds(tail) / 4.0, -2.0, 2.0),
        math.sqrt(tail),
        math.sqrt(v[0]),
        math.sqrt(v[1]),
        math.sqrt(v[2]),
        math.sqrt(v[4]),
        math.sqrt(gain),
        math.sqrt(v[6] / gain),
        math.tanh(10 * cash) * (1 - tail),
        math.tanh(10 * cash) * tail,
        float(j == 0) * math.tanh((cash + fee) * 8),
        float(j == 0) * math.sqrt(gain),
    )


def anchor(arm, p, tail):
    return m.clamp(p / (1.0 - tail) if arm == "conditional" else p, EPS, 1.0 - EPS)


def evaluate(model, v, j, cash, tail):
    arm = model["arm"]
    amount = m.SIZES[j]
    lo, hi = limits(cash, tail, amount)
    if lo > hi:
        return None
    p = heads.base_cash(model["table"], v, j)
    shift = e.apply(model["coeff"], terms(v, p, cash, tail, j), amount)
    q = heads.shifted(anchor(arm, p, tail), shift)
    return m.clamp(q * (1 - tail) if arm == "conditional" else q, lo, hi)
