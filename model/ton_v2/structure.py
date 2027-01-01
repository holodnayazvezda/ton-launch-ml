"""State-derived controls for transfer. Amounts are integers until a feature ratio is formed."""

from __future__ import annotations

import math

from tonml.core import require

from . import economics as econ
from . import heads
from . import market as m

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
    static = -m.stress.shock(x, y, fee, amount)(0) - econ.ADDITIONAL / amount
    own, one, all_f, edge, edge_one, edge_all = (
        a + econ.ADDITIONAL / amount for a in m.stress.stresses(state, amount)
    )
    key = (
        int(static <= -0.2)
        + 2 * int(own >= 0.2)
        + 4 * int(one >= 0.2)
        + 8 * int(all_f >= 0.2)
    )
    residual = max(0.0, 0.2 + static)
    risk = (
        0.78
        if key & 1
        else 0.40
        if key & 2
        else 0.24
        if key & 4
        else 0.12
        if key & 8
        else 0.035
    )
    fields = (
        *(float(fee == v) for v in (10, 25, 50, 100, 200, 300)),
        float(fee > 300),
        math.tanh(200 * amount / y),
        float(amount == m.SIZES[0]),
        math.tanh(15 * (one + static)),
        math.tanh(15 * (own + static)),
        math.tanh(15 * (all_f + static)),
        math.tanh(10 * (edge_all + static)),
        float(key & 1),
        static,
        math.tanh(50 * residual),
        float(own >= 0.2),
        float(one >= 0.2),
        float(all_f >= 0.2),
        float(edge_one >= 0.2),
        owner / max(1, q),
        main / max(1, q),
        math.tanh(q * 10 / x),
        math.tanh((edge - own) * 20),
    )
    require(len(fields) == len(NAMES), "Transfer width")
    return static, risk, key, fields


def raw_vector(parts, amount):
    """Common sample space even when the old OOF probabilities are absent."""
    state, signals = parts
    a, b, key, extra = intrinsic(state, amount)
    placeholders = [1.0 / 7] * 7
    first = m.stress.features(state, amount, placeholders)
    x = first[:3] + first[4:] + list(signals)
    fees = econ.vector(
        state, amount, placeholders, (*([0.0] * (len(m.SHOCK) + len(m.BASE))), *signals)
    )
    # Drop the part which reads the baseline probabilities.
    result = (*x, *fees[:-8], *extra)
    require(all(map(math.isfinite, result)), "Raw feature bounds")
    return a, b, key, result


def fusion(head, amount, base, raw, anchor, v):
    """Return a compact vector for forecast stacking. No target outcome enters this function."""
    binary = head == "stress20"
    small = float(amount == m.SIZES[0])
    innovation = (
        m.clamp(heads.log_odds(raw) - heads.log_odds(base), -4, 4)
        if binary
        else m.clamp(10 * (raw - base))
    )
    return (
        1.0,
        innovation,
        innovation * small,
        base * (1 if binary else 3),
        anchor,
        small,
        math.log(amount / m.SIZES[1]) / 2.0,
        v[0],
        v[2],
        v[4],
        v[5] + v[6],
    )
