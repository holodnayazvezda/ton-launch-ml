from __future__ import annotations

from functools import lru_cache

from . import envelope as base
from .core import require

CAPS = (200, 500, 1000)
LIMITS = tuple((10000 + b, 10000) for b in CAPS)
K = base.K


def triplet(code):
    require(type(code) is int and 0 <= code < K**3, "Invalid joint response")
    return code // (K * K), (code // K) % K, code % K


@lru_cache(maxsize=K**3, typed=True)
def targets(code):
    a, b, c = triplet(code)
    values = tuple(base.MATRIX[j] for j in (a, b, c))
    for v, w in zip(values, values[1:]):
        require(
            all(v[k] <= w[k] for k in (1, 3, 5, 6)) and v[7] >= w[7],
            "Non-nested joint response",
        )
    return values[0] + values[1] + values[2]


def pattern(items):
    a, b, c = items
    require(all(type(j) is int and 0 <= j < K for j in (a, b, c)), "Bad response bin")
    ix = (a * K + b) * K + c
    targets(ix)
    return ix


SUPPORT = tuple(
    sorted({pattern((0,) * j + (k,) * (3 - j)) for k in range(K) for j in range(3)})
)
