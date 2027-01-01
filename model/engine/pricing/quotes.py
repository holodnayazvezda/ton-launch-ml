"""Project a validated 15-second trade prefix into four stake-specific quotes."""

from __future__ import annotations

import math

from model.engine.common.artifacts import TON, require
from model.engine.features import observation as earliness
from model.engine.features import positions as entry_model
from model.engine.features import vectors as domain
from model.engine.features.transforms import compress
from model.engine.pricing.fees import COST

AGE = 15
STAKES = (TON // 10, TON // 2, TON, 2 * TON)
KEYS = tuple(map(str, STAKES))
CAP = (105, 100)
MARKET_COLUMNS = domain.columns("flow")


def _quote(state, amount, fee, shared, group):
    offered, token_reserve, coin_reserve, credit, limits = entry_model.context(
        state, amount, (CAP,)
    )
    if not offered:
        return None
    ((needed, visible, blocked),) = limits
    quantity = token_reserve * credit // (coin_reserve + credit)
    gross_exit = (coin_reserve + credit) * quantity // token_reserve
    net = gross_exit * 10000 // (10000 + fee) - amount - COST
    require(
        0 < quantity < token_reserve
        and needed > 0
        and visible == (quantity >= needed)
        and not (visible and blocked)
        and 0 <= gross_exit <= credit
        and -amount - COST <= net <= -COST,
        "Invalid integer entry quote or stationary proceeds",
    )
    # Multiplication stays in integer nanoton/raw-jetton units until the final ratio.
    margin = 10000 * math.log(
        quantity * coin_reserve * CAP[0] / (token_reserve * amount * CAP[1])
    )
    pricing = math.log(amount / TON), margin, net / amount, amount / coin_reserve
    require(all(map(math.isfinite, pricing)), "Nonfinite continuous pricing term")
    terms = (
        math.log(coin_reserve / TON),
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


def project(launch, events):
    """Validate the observation boundary before computing quotes."""
    activation_time = launch["activation_utc"]
    require(
        all(
            activation_time <= event["event_utc"] < activation_time + AGE
            for event in events
        ),
        "Observation escaped the +15 boundary",
    )
    market, _, offered = earliness.inputs(launch, events, AGE, "relative")
    state = entry_model.state({"launch": launch, "events": events})
    fee = state["parameters"]["base_fee_bps"]
    require(
        state["graduated_60s"] == market["graduated_60s"]
        and fee == market["base_fee_bps"],
        "Different +15 states",
    )
    shared = domain.vector(market, MARKET_COLUMNS)
    group = 0 if market["buyers"] == 0 else 1 if market["buyers"] < 5 else 2
    cells = {str(stake): _quote(state, stake, fee, shared, group) for stake in STAKES}
    require(
        (cells[str(TON)] is not None) == offered, "Wrong canonical quote eligibility"
    )
    return cells
