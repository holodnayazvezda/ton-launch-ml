"""Feasible profit-probability bounds given capped ROI and downside risk."""

from __future__ import annotations

import math

from model.engine.common.artifacts import require
from model.engine.pricing import costs, execution


def limits(cash, tail, amount):
    require(
        amount in execution.SIZES and 0 < tail < 1 and math.isfinite(cash),
        "Invalid point",
    )
    # Conditional means in [L,-.2], (-.2,0], (0,1].
    low_return = -1 - costs.COST / amount
    lower = max(0.0, cash + 0.2 * tail)
    upper = min(1 - tail, (cash + 0.2 - (0.2 + low_return) * tail) * 5)
    return lower, upper
