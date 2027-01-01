"""Combinations of two strictly earlier views. No cross-launch fitting at inference."""

from __future__ import annotations

import math

from ton_v2 import economics, heads, market
from tonml.core import require

NAMES = ("roi", "risk", "gain", "failed")
WEIGHTS = (0.75, 0.60, 0.25, 0.25)
MINIMUM = 1e-5


def bound(i, score, size):
    if i == 0:
        return max(-1 - economics.COST / size, min(1.0, score))
    return max(MINIMUM, min(1.0 - MINIMUM, score))


def features(size, old, pred):
    """Signed discrepancies between the two views, cash basis and event risk."""
    roi, risk, gain, miss = old
    r, loss, upper, refused, green, robust = pred
    small = float(size == market.SIZES[0])
    return (
        1.0,
        small,
        math.log(size / market.SIZES[1]) / 2,
        math.tanh(roi * 5),
        math.tanh((r - roi) * 10),
        math.tanh((r - roi) * 10) * small,
        risk,
        loss - risk,
        math.sqrt(loss) - math.sqrt(risk),
        small * (loss - risk),
        math.sqrt(risk) * small,
        math.sqrt(gain),
        math.sqrt(upper) - math.sqrt(gain),
        math.sqrt(upper),
        math.sqrt(green),
        math.sqrt(robust),
        math.sqrt(miss),
        math.sqrt(refused) - math.sqrt(miss),
        2 * gain * (1 - risk),
        gain * risk * 5,
        gain * miss * 5,
        green * loss * 5,
        (gain - upper) * 4,
        (green - upper) * 4,
        (upper - robust) * 4,
        math.tanh(10 * (r + economics.COST / size)),
    )


def predict(size, old, pred, methods):
    result = []
    for i, method in enumerate(methods):
        if not method["weight"]:
            result.append(old[i])
            continue
        w = method["weight"]
        require(0 < w <= 1, "Invalid blend")
        base = bound(i, (1 - w) * old[i] + w * pred[i], size)
        if method.get("w"):
            xx = features(size, old, pred)
            correction = math.fsum(u * v for u, v in zip(xx, method["w"], strict=True))
            change = max(-method["limit"], min(method["limit"], correction))
            base = bound(
                i, base + change if i == 0 else heads.shifted(base, change), size
            )
        result.append(base)
    require(
        len(result) == 4 and all(map(math.isfinite, result)),
        "Invalid combined prediction",
    )
    return result
