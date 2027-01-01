from __future__ import annotations

import math

from . import lab_early_features as features
from .core import TON, require

AMOUNTS = (TON // 10, TON // 2, TON, 2 * TON)
AMOUNT_KEYS = tuple(map(str, AMOUNTS))
ENGINE = features.strict.entry_model
CAP = (105, 100)
COST = features.strict.COST
MARKET_COLUMNS = features.strict.multihead.COLUMNS


def _quote(state, amount, fee, shared, group):
    offered, a, b, credit, limits = ENGINE.context(state, amount, (CAP,))
    if not offered:
        return None
    ((needed, visible, blocked),) = limits
    quantity = a * credit // (b + credit)
    gross_exit = (b + credit) * quantity // a
    net = gross_exit * 10000 // (10000 + fee) - amount - COST
    require(
        0 < quantity < a
        and needed > 0
        and visible == (quantity >= needed)
        and not (visible and blocked)
        and 0 <= gross_exit <= credit
        and -amount - COST <= net <= -COST,
        "Invalid integer entry quote or stationary proceeds",
    )
    # Multiplication stays in integer nanoton/raw-jetton units until the final ratio.
    margin = 10000 * math.log(quantity * b * CAP[0] / (a * amount * CAP[1]))
    pricing = math.log(amount / TON), margin, net / amount, amount / b
    require(all(map(math.isfinite, pricing)), "Nonfinite continuous pricing term")
    compress = features.strict.compress
    terms = (
        math.log(b / TON),
        compress(margin),
        float(visible),
        compress(-net * 10000 / amount),
    )
    return {
        "raw": (*shared, *terms),
        "visible": visible,
        "blocked": blocked,
        "min_out": needed,
        "quoted_out": quantity,
        "net": net,
        "slot": int(visible) * 6 + int(fee == 300) * 3 + group,
        "pricing": pricing,
    }
