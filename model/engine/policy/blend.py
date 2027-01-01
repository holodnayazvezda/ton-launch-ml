"""Combinations of two strictly earlier views. No cross-launch fitting at inference."""

from __future__ import annotations

import math

from model.engine.baseline import outcomes as heads
from model.engine.common.artifacts import require
from model.engine.pricing import costs as economics
from model.engine.pricing import execution as market

NAMES = ("roi", "risk", "gain", "failed")
MINIMUM = 1e-5


def bound(i, score, size):
    if i == 0:
        return max(-1 - economics.COST / size, min(1.0, score))
    return max(MINIMUM, min(1.0 - MINIMUM, score))


def features(size, old, pred):
    """Signed discrepancies between the two views, cash basis and event risk."""
    roi, risk, gain, miss = old
    (
        forest_roi,
        forest_risk,
        forest_gain,
        forest_miss,
        forest_profit,
        forest_robust_gain,
    ) = pred
    smallest_stake = float(size == market.SIZES[0])
    return (
        1.0,
        smallest_stake,
        math.log(size / market.SIZES[1]) / 2,
        math.tanh(roi * 5),
        math.tanh((forest_roi - roi) * 10),
        math.tanh((forest_roi - roi) * 10) * smallest_stake,
        risk,
        forest_risk - risk,
        math.sqrt(forest_risk) - math.sqrt(risk),
        smallest_stake * (forest_risk - risk),
        math.sqrt(risk) * smallest_stake,
        math.sqrt(gain),
        math.sqrt(forest_gain) - math.sqrt(gain),
        math.sqrt(forest_gain),
        math.sqrt(forest_profit),
        math.sqrt(forest_robust_gain),
        math.sqrt(miss),
        math.sqrt(forest_miss) - math.sqrt(miss),
        2 * gain * (1 - risk),
        gain * risk * 5,
        gain * miss * 5,
        forest_profit * forest_risk * 5,
        (gain - forest_gain) * 4,
        (forest_profit - forest_gain) * 4,
        (forest_gain - forest_robust_gain) * 4,
        math.tanh(10 * (forest_roi + economics.COST / size)),
    )


def predict(size, old, pred, methods):
    result = []
    for output_index, method in enumerate(methods):
        if not method["weight"]:
            result.append(old[output_index])
            continue
        weight = method["weight"]
        require(0 < weight <= 1, "Invalid blend")
        blended = bound(
            output_index,
            (1 - weight) * old[output_index] + weight * pred[output_index],
            size,
        )
        if method.get("w"):
            inputs = features(size, old, pred)
            correction = math.fsum(
                feature * coefficient
                for feature, coefficient in zip(inputs, method["w"], strict=True)
            )
            change = max(-method["limit"], min(method["limit"], correction))
            blended = bound(
                output_index,
                blended + change
                if output_index == 0
                else heads.shifted(blended, change),
                size,
            )
        result.append(blended)
    require(
        len(result) == 4 and all(map(math.isfinite, result)),
        "Invalid combined prediction",
    )
    return result
