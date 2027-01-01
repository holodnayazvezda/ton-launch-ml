from __future__ import annotations

import math

from model.engine.common.artifacts import require
from model.engine.features import pressure, sales


def terms(ref, anchor):
    z = ref["network"]
    b = pressure.logit(z)

    def difference(v, p):
        return pressure.clip((pressure.logit(v) - pressure.logit(p)) / 3.0)

    require(0 < z < 1 and 0 < anchor < 1, "Structural zeros must not be transformed")
    return (
        1.0,
        pressure.clip(4 * (pressure.logit(anchor) - b), math.log(4)),
        difference(z, 0.02),
        difference(ref["positive"], z),
        difference(ref["possible"], z),
        difference(ref["refused"], 0.1),
        difference(ref["severe"], 0.01),
        difference(ref["unsupported"], 0.05),
    )


def stress(launch, events, coeff):
    items = []
    for a in sales.features(launch, events):
        first = (sales.probability(a.early, coeff["early"]),)
        remaining = (
            (sales.probability(a.remaining, coeff["remaining"]),)
            if a.remaining is not None
            else None
        )
        items.append((a, first, remaining))
    return pressure.project(launch, events, items, use_owner=False)


def update(anchor, v, coeff):
    require(len(v) == 24 and 0 < anchor < 1, "Bad forecast input")
    change = pressure.clip(
        math.fsum(a * b for a, b in zip(v, coeff, strict=True)), math.log(3)
    )
    return 1 / (1 + math.exp(-pressure.logit(anchor) - change))
