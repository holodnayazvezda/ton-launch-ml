"""Stateless horizon-transition inference, given only p80 and first-window features."""

from __future__ import annotations

import math

import ton_tail_math as features
from tonml.core import require

TIMES = (50, 140, 200)
SPREAD = 0.5
MODES = ("unchanged", "direct_rate", "direct", "transition_rate", "transition")


def shift(p, x, w):
    require(
        type(p) in (float, int)
        and math.isfinite(p)
        and 0 < p < 1
        and len(x) == len(w) in (1, 5)
        and all(
            type(b) in (int, float) and math.isfinite(b) and abs(b) < 100 for b in w
        )
        and all(
            type(b) in (int, float) and math.isfinite(b) and abs(b) <= 1 for b in x
        ),
        "Probability shift",
    )
    step = math.fsum(a * b for a, b in zip(w, x, strict=True))
    if step == 0:
        return p
    if step > 0:
        q = p / (p + (1 - p) * math.exp(-step))
    else:
        u = p * math.exp(step)
        q = u / (1 - p + u)
    require(0 < q < 1, "Non-interior probability")
    return q


def project(p, stake, n, b, weights, horizon, mode="transition"):
    """Mix the two unseen branches, without a +75 or +80 observation."""
    x = (1.0, *features.x(p, stake, n, b))
    require(
        type(horizon) is int and horizon in TIMES and mode in MODES, "Horizon or mode"
    )
    require(mode != "unchanged" or weights is None, "Unexpected baseline adaptation")
    if mode == "unchanged":
        return p
    if mode.endswith("_rate"):
        x = (1.0,)
    require(
        len(weights) == (1 if mode.startswith("direct") else 2)
        and all(
            len(w) == len(x)
            and all(
                type(z) in (float, int) and math.isfinite(z) and abs(z) < 100 for z in w
            )
            for w in weights
        ),
        "Coefficient structure",
    )
    if p == 0:
        return 0.0
    if mode.startswith("direct"):
        return shift(p, x, weights[0])
    arrival = shift(SPREAD * p, x, weights[0])
    loss = shift(SPREAD * (1 - p), x, weights[1])
    q = p + ((1 - p) * arrival - p * loss)
    require(0 < q < 1, "Mixture bounds")
    return q
