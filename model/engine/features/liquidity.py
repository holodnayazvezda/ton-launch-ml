"""State-derived controls for transfer. Amounts are integers until a feature ratio is formed."""

from __future__ import annotations

import math

from model.engine.common.artifacts import require
from model.engine.pricing import costs as econ
from model.engine.pricing import execution

NAMES = (
    "fee_10",
    "fee_25",
    "fee_50",
    "fee_100",
    "fee_200",
    "fee_300",
    "fee_high",
    "quoted_fraction",
    "tiny",
    "largest_gap",
    "issuer_gap",
    "all_gap",
    "most_dangerous",
    "threshold",
    "self_cost",
    "base_delta",
    "issuer_harm",
    "largest_harm",
    "all_harm",
    "price_guard",
    "issuer_share",
    "sale_limit",
    "flow_limit",
    "reverse_pressure",
)


def intrinsic(state, amount):
    x, y, fee, owner, main, q = state
    flat_roi = -execution.stress.shock(x, y, fee, amount)(0) - econ.ADDITIONAL / amount
    (
        issuer_loss,
        largest_holder_loss,
        total_loss,
        issuer_edge,
        largest_holder_edge,
        total_edge,
    ) = (a + econ.ADDITIONAL / amount for a in execution.stress.stresses(state, amount))
    risk_flags = (
        int(flat_roi <= -0.2)
        + 2 * int(issuer_loss >= 0.2)
        + 4 * int(largest_holder_loss >= 0.2)
        + 8 * int(total_loss >= 0.2)
    )
    residual = max(0.0, 0.2 + flat_roi)
    risk = (
        0.78
        if risk_flags & 1
        else 0.40
        if risk_flags & 2
        else 0.24
        if risk_flags & 4
        else 0.12
        if risk_flags & 8
        else 0.035
    )
    fields = (
        *(float(fee == v) for v in (10, 25, 50, 100, 200, 300)),
        float(fee > 300),
        math.tanh(200 * amount / y),
        float(amount == execution.SIZES[0]),
        math.tanh(15 * (largest_holder_loss + flat_roi)),
        math.tanh(15 * (issuer_loss + flat_roi)),
        math.tanh(15 * (total_loss + flat_roi)),
        math.tanh(10 * (total_edge + flat_roi)),
        float(risk_flags & 1),
        flat_roi,
        math.tanh(50 * residual),
        float(issuer_loss >= 0.2),
        float(largest_holder_loss >= 0.2),
        float(total_loss >= 0.2),
        float(largest_holder_edge >= 0.2),
        owner / max(1, q),
        main / max(1, q),
        math.tanh(q * 10 / x),
        math.tanh((issuer_edge - issuer_loss) * 20),
    )
    require(len(fields) == len(NAMES), "Transfer width")
    return flat_roi, risk, risk_flags, fields


def raw_vector(parts, amount):
    """Common sample space even when the old OOF probabilities are absent."""
    state, signals = parts
    flat_roi, prior_risk, risk_flags, transfer_features = intrinsic(state, amount)
    placeholders = [1.0 / 7] * 7
    shock_features = execution.stress.features(state, amount, placeholders)
    base_features = shock_features[:3] + shock_features[4:] + list(signals)
    fees = econ.vector(
        state,
        amount,
        placeholders,
        (*([0.0] * (len(execution.SHOCK) + len(execution.BASE))), *signals),
    )
    # Drop the part which reads the baseline probabilities.
    result = (*base_features, *fees[:-8], *transfer_features)
    require(all(map(math.isfinite, result)), "Raw feature bounds")
    return flat_roi, prior_risk, risk_flags, result
