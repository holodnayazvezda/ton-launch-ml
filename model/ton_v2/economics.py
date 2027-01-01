"""Stressed ordinary payout, separated from the historical conditional task."""

from __future__ import annotations

import math

from tonml.core import TON, require

from . import heads
from . import market as m

ADDITIONAL = 10_000_000
COST = ADDITIONAL + m.stress.COST
NAMES = (
    "smallest",
    "fee_effect",
    "round_trip",
    "no_move_above20",
    "no_move_distance",
    "price_slack",
    "margin_over_size",
    "issuer_sell_payout",
    "largest_sell_payout",
    "all_sell_payout",
    "issuer_edge",
    "largest_edge",
    "all_edge",
)
NAMES += tuple(
    f"{state}_{term}"
    for state in ("issuer", "max", "all", "edge_issuer", "edge_max", "edge_all")
    for term in ("shock20", "distance20", "stress_logit")
)
NAMES += (
    "down_if_flat",
    "price_miss",
    "small_charge",
    "demand_low",
    "share_fees",
    "size_risk",
    "cost_gains",
    "fragility",
)


def vector(state, amount, v, flow):
    x, y, fee, *_ = state
    static = m.stress.shock(x, y, fee, amount)(0) + ADDITIONAL / amount
    cost = COST / amount
    stress = [u + ADDITIONAL / amount for u in m.stress.stresses(state, amount)]
    margin = 0.20 - static
    small = float(amount == m.SIZES[0])
    actor = flow[len(m.SHOCK) + len(m.BASE) + m.fm.FLOW.index("external_volume")]
    q = v[5] + v[6]
    fields = [
        small,
        fee / 300,
        5 * static,
        float(margin <= 0),
        math.tanh(80 * margin),
        math.tanh(10 * margin),
        math.tanh(80 * margin * amount / TON),
        *[math.tanh(z * 4) for z in stress],
    ]
    for z in stress:
        fields.extend(
            [float(z >= 0.20), math.tanh((z - 0.20) * 50), math.tanh(10 * (z - static))]
        )
    fields.extend(
        [
            float(margin <= 0) * (v[2] + v[3]),
            v[0] * small,
            small * fee / 300,
            small * actor,
            cost * fee / 30,
            v[2] * small,
            q * cost * 10,
            math.tanh(10 * (stress[-1] - 0.20)) * (1.0 - v[0]),
        ]
    )
    require(
        len(fields) == len(NAMES) and all(map(math.isfinite, fields)),
        "Execution features",
    )
    return tuple(fields)


def apply(model, x, amount):
    if model.get("kind") == "split":
        model = model["small" if amount == m.SIZES[0] else "large"]
    if model["kind"] == "ridge":
        require(len(x) == len(model["w"]), "Coefficient width")
        return m.clamp(
            math.fsum(a * b for a, b in zip(x, model["w"], strict=True)),
            -model["limit"],
            model["limit"],
        )
    return heads.delta(model, x)
