"""Age-15 joint label envelope. No learning, trading or policy changes.

Coordinates are (capped net ROI, large loss, nominal gain, nominal miss,
stressed profit, robust gain). Conditional and ordinary simulation may
differ on an unsupported operation. See joint15/design.json.
"""

from __future__ import annotations

import math
from functools import lru_cache

from tonml.core import require

SIZES = (100_000_000, 500_000_000, 1_000_000_000, 2_000_000_000)
WIDTH = 6
EPS = 1e-12


def _terms(size):
    require(type(size) is int and size in SIZES, "Unsupported joint stake")
    return -size - 16_967_256, -size // 5, -388735, size // 5 - 10_000_000


@lru_cache(maxsize=4)
def vertices(size):
    """Endpoints of each compatible class of individual outcomes."""
    a, k, d, c = _terms(size)
    points = [
        (a, 1, 1, 0, 0, 0),
        (a, 1, 0, 1, 0, 0),
        (a, 1, 0, 0, 0, 0),
        (k, 1, 0, 0, 0, 0),
        (d, 0, 0, 1, 0, 0),
        (k + 1, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 0),
        (1, 0, 0, 0, 1, 0),
        (c - 1, 0, 0, 0, 1, 0),
        *((r, 0, 1, 0, 1, b) for r in (c, size) for b in (0, 1)),
    ]
    return tuple((r / size, *row) for r, *row in points)


def _residuals(size, row):
    """All 17 defining inequalities, normalized to be <=0 on the hull.

    Let y be ordinary misses, z ordinary gains with nominal gain flag.
    y <= min(m,n), robust <= z <= min(g,p), y+z >= m+g-loss.
    For the lower support bound, increasing y costs A, increasing z costs
    B with A>B>0. For the upper bound maximize both. All constraints are
    affine here, so fixing the other coordinates gives an exact interval.
    """
    roi, loss, gain, miss, pos, robust = row
    a, k, d, c = _terms(size)
    n = 1 - loss - pos
    u = k + 1
    A, B = d - u, c - 1
    bottom = a * loss + u * n + pos
    top = k * loss + d * miss + B * pos + (size - B) * gain
    x = (k - a + d) * (miss - n)
    y = (k - a + size - B) * (gain - pos)
    return (
        -loss,
        -miss,
        -robust,
        robust - gain,
        robust - pos,
        gain + miss - 1,
        -n,
        miss + pos - 1,
        gain - loss - pos,
        (bottom + B * robust) / size - roi,
        (bottom + B * (miss + gain - loss)) / size - roi,
        (bottom + A * (miss - loss) + B * gain) / size - roi,
        (bottom + A * (miss + gain - loss - pos) + B * pos) / size - roi,
        roi - top / size,
        roi - (top - x) / size,
        roi - (top - y) / size,
        roi - (top - x - y) / size,
    )


def excess(size, row):
    return max(0.0, max(_residuals(size, row)))


def interval(size, row):
    """Feasible stressed profit range with the other five numbers unchanged."""
    low, high = 0.0, 1.0
    base = _residuals(size, (*row[:4], 0.0, row[5]))
    unit = _residuals(size, (*row[:4], 1.0, row[5]))
    for a, b in zip(base, unit, strict=True):
        if abs(b - a) < 1e-14:
            if a > EPS:
                return None
        elif b > a:
            high = min(high, -a / (b - a))
        else:
            low = max(low, -a / (b - a))
    if low > high + EPS:
        return None
    if low > high:
        low = high = min(1.0, max(0.0, (low + high) * 0.5))
    return low, high


def _dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def _minus(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def _affine(target, active):
    """Project onto the affine span using reorthogonalized QR of edges."""
    first = active[0]
    q, columns = [], []
    for v in active[1:]:
        w = _minus(v, first)
        col = [0.0] * len(q)
        for _ in range(2):
            for i, b in enumerate(q):
                step = _dot(w, b)
                col[i] += step
                w = tuple(x - step * y for x, y in zip(w, b, strict=True))
        length = math.hypot(*w)
        require(length > 1e-14, "Dependent simplex")
        q.append(tuple(x / length for x in w))
        columns.append([*col, length])
    direction = _minus(target, first)
    weights = [_dot(direction, b) for b in q]
    for i in reversed(range(len(weights))):
        x = weights[i] / columns[i][i]
        weights[i] = x
        for j in range(i):
            weights[j] -= x * columns[i][j]
    return [1 - math.fsum(weights), *weights]


def _combine(weights, active):
    # A floating-point sum of non-negative normalized weights can be one
    # ulp above 1. Keep each coordinate in its own closed vertex range.
    return tuple(
        min(max(col), max(min(col), _dot(weights, col)))
        for col in zip(*active, strict=True)
    )


def certificate(size, target, point):
    """Largest negative directional derivative to a vertex, divided by two."""
    direction = _minus(target, point)
    return max(_dot(direction, _minus(v, point)) for v in vertices(size))


def project(size, row):
    """Closest profile in Euclidean distance using a small active simplex.

    In a major cycle enter the vertex with largest positive gap. Move to
    the orthogonal projection of the affine span, dropping vertices at
    the boundary if necessary. Accept only with a hull-wide certificate.
    """
    lower = _terms(size)[0] / size
    target = tuple(float(x) for x in row)
    require(
        len(target) == WIDTH
        and all(math.isfinite(x) for x in target)
        and lower <= target[0] <= 1
        and all(0 <= x <= 1 for x in target[1:]),
        "Invalid joint input",
    )
    if excess(size, target) <= EPS:
        return target
    hull = vertices(size)
    point = min(hull, key=lambda v: math.dist(v, target))
    active = [point]
    weights = [1.0]
    for _ in range(64):
        direction = _minus(target, point)
        gap, j = max((_dot(direction, _minus(v, point)), i) for i, v in enumerate(hull))
        if gap <= 1e-13:
            require(excess(size, point) <= EPS, "Invalid convex combination")
            return point
        require(hull[j] not in active and len(active) <= WIDTH, "Joint support rank")
        active.append(hull[j])
        weights.append(0.0)
        while True:
            affine = _affine(target, active)
            if min(affine) >= -1e-14:
                cleaned = [max(0.0, w) for w in affine]
                total = math.fsum(cleaned)
                weights = [w / total for w in cleaned]
                point = _combine(weights, active)
                break
            alpha, leave = min(
                (w / (w - v), i)
                for i, (w, v) in enumerate(zip(weights, affine, strict=True))
                if v < 0
            )
            active.pop(leave)
            weights = [
                max(0.0, w + alpha * (v - w))
                for i, (w, v) in enumerate(zip(weights, affine, strict=True))
                if i != leave
            ]
            require(len(weights) > 0, "Empty active simplex")
    raise ValueError("Joint projection did not converge")
