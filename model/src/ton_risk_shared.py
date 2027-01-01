"""Causal smoothing of missing historical resolution. Pure Python, no I/O."""

from __future__ import annotations

import math

from tonml.core import require

STRENGTH = 32
LOCKED = (0, 2, 3, 4)


def check(p):
    require(
        len(p) == 6
        and all(type(v) in (float, int) and math.isfinite(v) and 0 < v < 1 for v in p)
        and abs(math.fsum(p) - 1) < 2e-12,
        "Not a valid active profile",
    )


def condition(p, mass):
    """Replace unscorable mass, preserving the original +20 probability."""
    check(p)
    require(0 < mass < 1 - p[5], "Unsupported mass would consume the +20 estimate")
    residual = 1 - p[5] - mass
    scale = residual / math.fsum(p[j] for j in LOCKED)
    values = [v * scale if j in LOCKED else v for j, v in enumerate(p)]
    values[1] = mass
    check(values)
    return values


def conservative(p, extra):
    """Reserve mass for newly unresolved ordinary cases, conditional on being resolvable."""
    check(p)
    require(0 <= extra < 1, "Invalid ordinary resolution increment")
    updated = [v * (1 - extra) for v in p]
    updated[1] += extra
    check(updated)
    return updated


def forecast(active, n, unresolved, more):
    """One prediction at a time; no label argument. One donor per launch."""
    require(
        0 < len(active) <= 4
        and all(type(i) is int for i in (n, unresolved, more))
        and min(n, unresolved, more) >= 0
        and unresolved + more <= n,
        "Invalid donor counts",
    )
    for p in active:
        check(p)
    bound = (1 - 1e-8) * (1 - max(p[5] for p in active))
    ref = math.fsum(p[1] for p in active) / len(active)

    def pooled(k, m):
        return min(bound, (k + STRENGTH * m) / (n + STRENGTH))

    shared = pooled(unresolved, ref)
    # Real R1 never has every resolved donor switched to unknown. Keep all
    # supported states positive even at that degenerate endpoint.
    extra = min(1 - 1e-8, more / (n - unresolved)) if n > unresolved else 0
    q = [condition(p, shared) for p in active]
    direct = [condition(p, pooled(unresolved + more, ref)) for p in active]
    return {
        "shared": q,
        "naive": [condition(p, pooled(unresolved, p[1])) for p in active],
        "common": [condition(p, min(bound, ref)) for p in active],
        "historical": [
            condition(p, min(bound, (unresolved + 0.5) / (n + 1) if n else ref))
            for p in active
        ],
        "ordinary": [conservative(p, extra) for p in q],
        "direct": direct,
    }
