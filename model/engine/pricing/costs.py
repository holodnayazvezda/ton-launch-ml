"""Stressed ordinary payout, separated from the historical conditional task."""

from __future__ import annotations

import math

from model.engine.baseline import outcomes as heads
from model.engine.common.artifacts import TON, require
from model.engine.pricing import execution

ADDITIONAL = 10_000_000
COST = ADDITIONAL + execution.stress.COST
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
    flat_loss = execution.stress.shock(x, y, fee, amount)(0) + ADDITIONAL / amount
    cost = COST / amount
    stress_losses = [
        scenario_loss + ADDITIONAL / amount
        for scenario_loss in execution.stress.stresses(state, amount)
    ]
    loss_margin = 0.20 - flat_loss
    smallest_stake = float(amount == execution.SIZES[0])
    external_volume = flow[
        len(execution.SHOCK)
        + len(execution.BASE)
        + execution.probabilities.FLOW.index("external_volume")
    ]
    gain_probability = v[5] + v[6]
    fields = [
        smallest_stake,
        fee / 300,
        5 * flat_loss,
        float(loss_margin <= 0),
        math.tanh(80 * loss_margin),
        math.tanh(10 * loss_margin),
        math.tanh(80 * loss_margin * amount / TON),
        *[math.tanh(loss * 4) for loss in stress_losses],
    ]
    for loss in stress_losses:
        fields.extend(
            [
                float(loss >= 0.20),
                math.tanh((loss - 0.20) * 50),
                math.tanh(10 * (loss - flat_loss)),
            ]
        )
    fields.extend(
        [
            float(loss_margin <= 0) * (v[2] + v[3]),
            v[0] * smallest_stake,
            smallest_stake * fee / 300,
            smallest_stake * external_volume,
            cost * fee / 30,
            v[2] * smallest_stake,
            gain_probability * cost * 10,
            math.tanh(10 * (stress_losses[-1] - 0.20)) * (1.0 - v[0]),
        ]
    )
    require(
        len(fields) == len(NAMES) and all(map(math.isfinite, fields)),
        "Execution features",
    )
    return tuple(fields)


def apply(model, x, amount):
    if model.get("kind") == "split":
        model = model["small" if amount == execution.SIZES[0] else "large"]
    if model["kind"] == "ridge":
        require(len(x) == len(model["w"]), "Coefficient width")
        return execution.clamp(
            math.fsum(
                feature * coefficient
                for feature, coefficient in zip(x, model["w"], strict=True)
            ),
            -model["limit"],
            model["limit"],
        )
    return heads.delta(model, x)
