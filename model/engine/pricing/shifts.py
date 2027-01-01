from __future__ import annotations

import math

from model.engine.baseline import aggregation as envelope
from model.engine.common.artifacts import require

BOUNDS = ((-math.log(2.0), math.log(2.0)), (0.0, 1.0))
CLAMP = math.log(4.0)
EPS = 1e-12


def logit(probability):
    require(
        type(probability) in (float, int)
        and math.isfinite(probability)
        and 0 <= probability <= 1,
        "Expected a finite probability",
    )
    clipped = min(1 - EPS, max(EPS, probability))
    return math.log(clipped) - math.log1p(-clipped)


def difference(adaptive, fixed, blocked):
    require(type(blocked) is bool, "A known 1 TON quote is required")
    if blocked:
        require(adaptive == fixed == 0, "Nonzero blocked anchor")
        return 0.0
    return min(CLAMP, max(-CLAMP, logit(adaptive) - logit(fixed)))


def adjustment(delta, coefficients):
    require(
        type(delta) in (int, float)
        and abs(delta) <= CLAMP
        and len(coefficients) == 2
        and all(
            type(v) in (int, float) and lo <= v <= hi
            for v, (lo, hi) in zip(coefficients, BOUNDS, strict=True)
        ),
        "Invalid transfer coefficients",
    )
    intercept, slope = coefficients
    return intercept + slope * delta


def transform(joint, offset):
    require(
        type(offset) in (int, float)
        and math.isfinite(offset)
        and abs(offset) <= CLAMP + BOUNDS[0][1] + 1e-12,
        "Invalid odds shift",
    )
    envelope.valid(joint)
    factor = math.exp(offset)
    weighted = [
        mass * (factor if flags[2] else 1.0)
        for mass, flags in zip(joint, envelope.MATRIX, strict=True)
    ]
    scale = math.fsum(weighted)
    return envelope.valid(tuple(v / scale for v in weighted))
