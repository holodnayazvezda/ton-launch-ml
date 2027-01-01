"""A common, causal odds correction across stakes for fixed-exit probability profiles."""

from __future__ import annotations

import math

from . import lab_joint_tilt as odds
from .core import TON, require

api = odds.api
PRIOR = (0.0, 0.5)
BOUNDS = ((-math.log(2.0), math.log(2.0)), (0.0, 1.0))
RIDGE = 16.0
CLAMP = math.log(4.0)
EPS = 1e-12


def logit(probability):
    require(
        type(probability) in (float, int) and math.isfinite(probability) and 0 <= probability <= 1,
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
    api.net.v.valid(joint)
    factor = math.exp(offset)
    weighted = [
        mass * (factor if flags[2] else 1.0)
        for mass, flags in zip(joint, api.net.v.MATRIX, strict=True)
    ]
    scale = math.fsum(weighted)
    return api.net.v.valid(tuple(v / scale for v in weighted))


def predict(cells, model, experience, adaptive, coefficients):
    """Reuse the same odds multiplier for all eligible amounts within one activation."""
    require(set(cells) == set(api.KEYS), "All four amounts are required")
    anchor = cells[str(TON)]
    if anchor is None:
        require(all(v is None for v in cells.values()), "Unavailable 1 TON anchor")
        return {k: None for k in api.KEYS}
    require(all(v is not None for v in cells.values()), "Partial price panel")
    baseline = api.predict(anchor, TON, model)["network"]
    delta = difference(adaptive, baseline, anchor["blocked"])
    shift = adjustment(delta, coefficients)
    result = {}
    for z in api.KEYS:
        cell = cells[z]
        if cell["blocked"]:
            result[z] = api.predict(cell, int(z), model, experience)
            continue
        require(cell["pricing"][0] == math.log(int(z) / TON), "Wrong amount order")
        basis, joint = odds._pooled(cell, model)
        adjusted = transform(joint, shift)
        result[z] = odds._compatible(
            cell, int(z), model, experience, basis, api.net.v.summarize(adjusted)
        )
    return result
