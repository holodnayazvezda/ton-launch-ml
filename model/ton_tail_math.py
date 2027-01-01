"""Two nested terminal-return cutoffs. Stateless implementation of a locked TON model."""

from __future__ import annotations

import math

from tonml.core import require

STAKES = (100_000_000, 500_000_000, 1_000_000_000, 2_000_000_000)
CENTER = math.log(0.1) - math.log(0.9)


def x(p, stake, n, b):
    require(
        type(n) is type(b) is int
        and 0 <= b <= n < 1000
        and stake in STAKES
        and type(stake) is int
        and type(p) in (float, int)
        and math.isfinite(p)
        and 0 <= p < 1,
        "First-threshold inputs",
    )
    strength = (
        -1.0
        if p == 0
        else max(-1.0, min(1.0, (math.log(p) - math.log1p(-p) - CENTER) / 3))
    )
    amount = max(-1.0, min(1.0, math.log(stake / 500_000_000) / math.log(5)))
    return (strength, amount, n / (n + 2), (2 * b - n) / (n + 2))


def score(p, stake, n, b, weights):
    features = x(p, stake, n, b)
    require(
        len(weights) == 2
        and all(
            len(w) == 5
            and 0 <= w[1] <= 5
            and all(
                type(a) in (float, int) and math.isfinite(a) and abs(a) < 100 for a in w
            )
            for w in weights
        ),
        "Conditional weights",
    )
    estimates = [p]
    for w in weights:
        value = w[0] + math.fsum(a * y for a, y in zip(w[1:], features, strict=True))
        estimates.append(estimates[-1] / (1 + math.exp(-value)))
    return estimates[1], estimates[2]
