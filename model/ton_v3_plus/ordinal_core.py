"""Monotone conditional probabilities with a separate unresolved branch.

Pure scalar CPU serving, shared with the research replay. No fitting or IO.
"""

from __future__ import annotations

import math

from tonml.core import require


def descending(p):
    """Least-squares projection onto decreasing cumulative probabilities."""
    blocks = []
    for u in p:
        require(math.isfinite(u) and 0 <= u <= 1, "Invalid odds")
        blocks.append((u, 1))
        while (
            len(blocks) > 1
            and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]
        ):
            b, m = blocks.pop()
            a, n = blocks.pop()
            blocks.append((a + b, n + m))
    return [v / n for v, n in blocks for _ in range(n)]


def combine(unresolved, refusal, tail):
    """Separate unconditional mass, not independent events to be added arbitrarily."""
    u, m = unresolved, refusal
    require(0 <= u < 1 and 0 <= m < 1 and len(tail) == 6, "Invalid conditional masses")
    p = descending(tail)
    accepted = (1 - u) * (1 - m)
    known_loss = accepted * (1 - p[0])
    yes = accepted * p[3]
    miss = (1 - u) * m
    nominal = accepted * p[5]
    r = {
        "positive": yes,
        "nominal20": nominal,
        "loss20": u + known_loss,
        "unresolved": u,
        "miss": miss,
        "loss_known_joint": known_loss,
        "filled_resolved": accepted,
        "loss20_given_filled_resolved": 1 - p[0],
        "positive_given_filled_resolved": p[3],
    }
    require(
        all(0 <= v <= 1 for v in r.values())
        and abs(math.fsum((u, miss, accepted)) - 1) < 1e-12
        and 0 <= nominal <= yes
        and yes + r["loss20"] + miss <= 1 + 1e-12
        and abs(known_loss + u - r["loss20"]) < 1e-12,
        "Probability coherence",
    )
    return r


def linear(params, x, stake_index):
    z = [
        max(-5.0, min(5.0, (u - a) / b))
        for u, a, b in zip(x, params["center"], params["scale"], strict=True)
    ]
    alpha = params["intercept"][stake_index]
    return [
        1
        / (1 + math.exp(-math.fsum([a, *(u * w for u, w in zip(z, row, strict=True))])))
        for a, row in zip(alpha, params["slopes"], strict=True)
    ]


def all_sizes(model, x, *, branch="ordinal"):
    require(branch in ("ordinal", "pooled"), "No other production branch")
    require(len(x) == 8 and all(math.isfinite(v) for v in x), "Unusable features")
    out = {}
    models = model["models"]
    for i, size in enumerate(model["sizes"]):
        u = linear(models["unresolved"], x, i)[0]
        m = linear(models["miss_given_resolved"], x, i)[0]
        tail = linear(models[branch], x, i)
        out[str(size)] = combine(u, m, tail)
    return out
