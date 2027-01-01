"""Coherent six marginal probabilities, scoped to the new 80/85/245 replay.

A gain of at least 20% nominal implies a positive payment net of the extra
10M nTON for every tested size. A refused attempt pays 388735 nTON and can
never be a 20% loss here. Every unresolved attempt is fully written off.
The constraints do NOT transfer to arbitrary labels or other simulators.
"""

from __future__ import annotations

import math

from model.engine.common.artifacts import require

FIELDS = ("positive", "nominal20", "loss20", "unresolved", "miss", "loss_known_joint")
SIZES = (100_000_000, 500_000_000, 1_000_000_000, 2_000_000_000)


def components(q):
    """Observed status masses. The loss is based on the simulator's lower bound."""
    return {
        "gain": q["nominal20"],
        "other_positive": q["positive"] - q["nominal20"],
        "known_loss": q["loss_known_joint"],
        "unknown": q["unresolved"],
        "miss": q["miss"],
        "remaining": 1.0 - math.fsum((q["miss"], q["loss20"], q["positive"])),
    }


def project(q):
    """Euclidean closest feasible forecast. Sum of six squared errors cannot grow.

    Solve the KKT system for one multiplier t>=0 on p + (u+k) + m <= 1.
    For fixed t the two pairs (p,g) and (u,k) and the refusal mass m are
    separable. With the constraint active the total is monotone in t.
    """
    a, b, c, d, e, f = (q[k] for k in FIELDS)
    require(
        all(math.isfinite(x) and 0 <= x <= 1 for x in (a, b, c, d, e, f)),
        "Invalid probability",
    )

    def blocks(t):
        p = a - t
        if p >= b:
            g = b
        else:
            p = g = max(0.0, (p + b) / 2.0)
        h = c - t
        u = (h + 2 * d - f) / 3.0
        k = (h + 2 * f - d) / 3.0
        if u < 0:
            u = 0.0
            k = max(0.0, (h + f) / 2.0)
        elif k < 0:
            k = 0.0
            u = max(0.0, (h + d) / 2.0)
        m = max(0.0, e - t)
        total = math.fsum((p, u + k, m))
        return total, (p, g, u + k, u, m, k)

    total, v = blocks(0.0)
    if total > 1:
        lo, hi = 0.0, 2.0
        for _ in range(55):
            mid = (lo + hi) / 2
            if blocks(mid)[0] > 1:
                lo = mid
            else:
                hi = mid
        total, v = blocks(hi)
    out = dict(zip(FIELDS, v, strict=True))
    require(
        total <= 1 and min(components(out).values()) >= 0,
        "Inconsistent outcome partition",
    )
    return out


def direct(model, x):
    require(
        len(x) == 8
        and all(math.isfinite(u) for u in x)
        and tuple(model["sizes"]) == SIZES,
        "Features and stake order",
    )
    out = {}
    for stake in SIZES:
        key = str(stake)
        controls = model["controls"][key]
        scores = {}
        for label in FIELDS:
            spec = controls[label]
            par = spec["logistic"]
            p = spec["constant"]
            if par is not None:
                beta = par["coef"]
                terms = [beta[0]]
                for raw, center, scale, w in zip(
                    x, par["mean"], par["std"], beta[1:], strict=True
                ):
                    terms.append(w * max(-5.0, min(5.0, (raw - center) / scale)))
                p = 1.0 / (1.0 + math.exp(-math.fsum(terms)))
            scores[label] = p
        out[key] = scores
    return out


def view(model, features):
    return {k: project(v) for k, v in direct(model, features).items()}
