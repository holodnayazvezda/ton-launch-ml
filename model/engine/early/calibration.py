"""Portable residual offsets. Each component is optional and separate from V3."""

from __future__ import annotations

import math

from model.engine.common.artifacts import require
from model.engine.policy import blend as combine


def group(fee, stake_index, roi, p_growth):
    # Avoid thin buckets for infrequent fees. The gate uses no realized payouts.
    family = "low" if fee <= 50 else "high" if fee >= 250 else "middle"
    width = "small" if stake_index == 0 else "ordinary"
    strength = "hot" if roi > 0 or p_growth >= 0.1 else "usual"
    return f"{family}/{width}/{strength}"


def shift(target_index, value, shift_by, size):
    if not shift_by:
        return value
    if target_index == 0:
        adjusted = value + shift_by
    else:
        require(0 < value < 1 and abs(shift_by) <= 1.00001, "Bad adjustment input")
        odds_multiplier = math.exp(shift_by)
        adjusted = value * odds_multiplier / (1 - value + value * odds_multiplier)
    return combine.bound(target_index, adjusted, size)


def correction(params, kind, before, fee, stake_index, size):
    offset = params[kind]
    if kind == "context":
        offset = offset.get(group(fee, stake_index, before[0], before[2]), [0.0] * 6)
    return tuple(
        shift(target_index, value, offset[target_index], size)
        for target_index, value in enumerate(before)
    )


def revise(target_index, base, predictions, rule, size):
    weight = rule["weight"]
    if not weight:
        return base
    require(0 < weight <= 1 and 1 <= len(rule["members"]) <= 2, "Blend weights")
    ensemble_mean = math.fsum(
        predictions[member][target_index] for member in rule["members"]
    ) / len(rule["members"])
    return combine.bound(
        target_index, (1 - weight) * base + weight * ensemble_mean, size
    )
