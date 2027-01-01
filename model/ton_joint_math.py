"""A four-bit distribution over sale-time counterfactuals, given fixed marginals."""

from __future__ import annotations

import itertools
import math

from tonml.core import require

TIMES = (50, 80, 140, 200)
BITS = tuple(itertools.product((0, 1), repeat=4))
EDGES = tuple(itertools.combinations(range(4), 2))
SCENARIOS = tuple("".join(map(str, row)) for row in BITS)
EVENTS = {
    "any": tuple(bool(sum(z)) for z in BITS),
    "adjacent": tuple(any(x and y for x, y in itertools.pairwise(z)) for z in BITS),
    "all": tuple(sum(z) == 4 for z in BITS),
    "single": tuple(sum(z) == 1 for z in BITS),
    "lost": tuple(z[1] == 1 and z[2] == 0 for z in BITS),
    "later": tuple(z[1] == 0 and max(z[2:]) == 1 for z in BITS),
}


def validate(probs):
    require(
        len(probs) == 4
        and all(
            type(q) in (float, int) and math.isfinite(q) and 0 <= q <= 1 for q in probs
        ),
        "Invalid marginal",
    )
    return tuple(map(float, probs))


def pair(p, q, beta):
    """Fixed margins. Positive root in a form stable at nearly equal probabilities."""
    require(0 <= p <= 1 and 0 <= q <= 1 and 0 <= beta <= 12, "Invalid pair law")
    h = math.expm1(beta)
    delta = abs(p - q)
    low = min(p, q) * (1 - max(p, q))
    a = 1 + h * delta
    root = math.sqrt(a * a + 4 * h * low)
    small = 2 * low / (a + root)
    k = 2 * (1 + h)
    # Complementing both indicators leaves the odds ratio unchanged.
    return (
        k * (1 - p) * (1 - q) / (1 + h * ((1 - p) + (1 - q)) + root),
        small + max(q - p, 0.0),
        small + max(p - q, 0.0),
        k * p * q / (1 + h * (p + q) + root),
    )


def check(law, p):
    require(
        len(law) == 16
        and all(0 <= a <= 1 + 2e-13 for a in law)
        and abs(math.fsum(law) - 1) < 2e-13
        and all(
            abs(math.fsum(a for a, z in zip(law, BITS, strict=True) if z[j]) - q)
            < 2e-13
            for j, q in enumerate(p)
        ),
        "Incoherent scenario probabilities",
    )
    return tuple(law)


def chain(probs, beta):
    p = validate(probs)
    require(
        len(beta) == 3 and all(type(b) in (float, int) and 0 <= b <= 12 for b in beta),
        "Invalid interactions",
    )
    law = [1 - p[0], p[0]]
    for j, b in enumerate(beta):
        joint = pair(p[j], p[j + 1], b)
        nxt = []
        for i, v in enumerate(law):
            given = i % 2
            d = p[j] if given else 1 - p[j]
            for k in range(2):
                nxt.append(v * (joint[2 * given + k] / d) if d else 0.0)
        law = nxt
    return check(law, p)


def mixed(probs, weight):
    p = validate(probs)
    require(type(weight) in (float, int) and 0 <= weight <= 1, "Invalid mixture")
    law = []
    for z in BITS:
        lo = max((q for q, x in zip(p, z, strict=True) if not x), default=0.0)
        hi = min((q for q, x in zip(p, z, strict=True) if x), default=1.0)
        ind = math.prod(q if x else 1 - q for q, x in zip(p, z, strict=True))
        law.append((1 - weight) * ind + weight * max(0.0, hi - lo))
    return check(law, p)


def events(law):
    require(
        len(law) == 16
        and all(0 <= v <= 1 + 2e-13 for v in law)
        and abs(math.fsum(law) - 1) < 2e-13,
        "Invalid law",
    )
    return {
        name: min(1.0, math.fsum(v for v, keep in zip(law, mask, strict=True) if keep))
        for name, mask in EVENTS.items()
    }
