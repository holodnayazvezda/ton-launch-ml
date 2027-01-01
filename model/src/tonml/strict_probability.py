from __future__ import annotations

import math

from . import domain, entry_model, multihead
from .core import require
from .score import compress

COST = 6_967_256


def normalize(values, center, scale):
    result = tuple(
        max(-5.0, min(5.0, (v - m) / s))
        for v, m, s in zip(values, center, scale, strict=True)
    )
    require(all(math.isfinite(v) for v in values), "Malformed reliability inputs")
    return result
