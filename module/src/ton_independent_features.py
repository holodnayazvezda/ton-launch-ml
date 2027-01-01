"""Runtime math for the history-free +15 head. No scoring state carried across tokens."""

from __future__ import annotations

import math

import ton_pressure_features as pf
import ton_sale_features as sf
from tonml.core import require


def terms(ref, anchor):
    z = ref["network"]
    b = pf.logit(z)

    def difference(v, p):
        return pf.clip((pf.logit(v) - pf.logit(p)) / 3.0)

    require(0 < z < 1 and 0 < anchor < 1, "Structural zeros must not be transformed")
    return (
        1.0,
        pf.clip(4 * (pf.logit(anchor) - b), math.log(4)),
        difference(z, 0.02),
        difference(ref["positive"], z),
        difference(ref["possible"], z),
        difference(ref["refused"], 0.1),
        difference(ref["severe"], 0.01),
        difference(ref["unsupported"], 0.05),
    )


def stress(launch, events, coeff):
    items = []
    for a in sf.features(launch, events):
        first = (sf.probability(a.early, coeff["early"]),)
        remaining = (
            (sf.probability(a.remaining, coeff["remaining"]),)
            if a.remaining is not None
            else None
        )
        items.append((a, first, remaining))
    return pf.project(launch, events, items, use_owner=False)


def update(anchor, v, coeff):
    require(len(v) == 24 and 0 < anchor < 1, "Bad forecast input")
    change = pf.clip(
        math.fsum(a * b for a, b in zip(v, coeff, strict=True)), math.log(3)
    )
    return 1 / (1 + math.exp(-pf.logit(anchor) - change))
