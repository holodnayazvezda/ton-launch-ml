"""Portable residual offsets. Each component is optional and separate from V3."""

from __future__ import annotations

import math

from ton_v3 import combine
from tonml.core import require


def group(fee, j, roi, p_growth):
    # Avoid thin buckets for infrequent fees. The gate uses no realized payouts.
    family = "low" if fee <= 50 else "high" if fee >= 250 else "middle"
    width = "small" if j == 0 else "ordinary"
    strength = "hot" if roi > 0 or p_growth >= 0.1 else "usual"
    return f"{family}/{width}/{strength}"


def shift(i, p, shift_by, size):
    if not shift_by:
        return p
    if i == 0:
        q = p + shift_by
    else:
        require(0 < p < 1 and abs(shift_by) <= 1.00001, "Bad adjustment input")
        u = math.exp(shift_by)
        q = p * u / (1 - p + p * u)
    return combine.bound(i, q, size)


def correction(params, kind, before, fee, j, size):
    offset = params[kind]
    if kind == "context":
        offset = offset.get(group(fee, j, before[0], before[2]), [0.0] * 6)
    return tuple(shift(i, p, offset[i], size) for i, p in enumerate(before))


def revise(i, base, predictions, rule, size):
    beta = rule["weight"]
    if not beta:
        return base
    require(0 < beta <= 1 and 1 <= len(rule["members"]) <= 2, "Blend weights")
    avg = math.fsum(predictions[k][i] for k in rule["members"]) / len(rule["members"])
    return combine.bound(i, (1 - beta) * base + beta * avg, size)
