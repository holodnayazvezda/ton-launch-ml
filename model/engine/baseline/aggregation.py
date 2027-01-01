from __future__ import annotations

import math
import struct

from model.engine.common.artifacts import require

PAIRS = tuple((a, b) for a in range(4) for b in range(a, 4))
CLASSES = ("miss", "unsupported", *(f"lo{a}_hi{b}" for a, b in PAIRS))
K = len(CLASSES)
TARGETS = (
    "positive_low",
    "positive_high",
    "up20_low",
    "up20_high",
    "down20_low",
    "down20_high",
)
TAGS = ("bucket", "ridge", "forest", "hybrid", "memory", "tandem")
NAMES = (*TARGETS, "unsupported", "miss")


def target(z):
    require(type(z) is int and 0 <= z < K, "Unknown response state")
    if z == 0:
        return (0, 0, 0, 0, 0, 0, 0, 1)
    if z == 1:
        return (0, 1, 0, 1, 0, 1, 1, 0)
    lo, hi = PAIRS[z - 2]
    return tuple(
        map(int, (lo >= 2, hi >= 2, lo >= 3, hi >= 3, hi == 0, lo == 0, False, False))
    )


MATRIX = tuple(target(z) for z in range(K))


def valid(q):
    require(
        len(q) == K
        and all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in q)
        and abs(math.fsum(q) - 1) < 1e-10,
        "Bad interval distribution",
    )
    return q


def summarize(q):
    valid(q)
    rates = {
        key: min(1.0, math.fsum(v for v, y in zip(q, MATRIX, strict=True) if y[i]))
        for i, key in enumerate(NAMES)
    }
    for k in ("positive", "up20", "down20"):
        require(
            rates[k + "_low"] <= rates[k + "_high"]
            and rates[k + "_high"] <= 1 - rates["miss"] + 1e-12,
            "Incorrect interval",
        )
    require(
        rates["up20_low"] <= rates["positive_low"]
        and rates["up20_high"] <= rates["positive_high"]
        and rates["positive_low"] + rates["down20_high"] <= 1 + 1e-12
        and rates["positive_high"] + rates["down20_low"] <= 1 + 1e-12,
        "Inconsistent signs",
    )
    return rates


def normalize(values, center, scale):
    result = tuple(
        max(-5.0, min(5.0, (v - m) / s))
        for v, m, s in zip(values, center, scale, strict=True)
    )
    require(all(math.isfinite(v) for v in values), "Malformed reliability inputs")
    return result


def ridge(linear, raw):
    x = normalize(raw, linear["center"], linear["sd"])
    z = [
        b + math.fsum(coeff * v for coeff, v in zip(row, x, strict=True))
        for b, row in zip(linear["bias"], linear["weights"], strict=True)
    ]
    scale = max(z)
    p = [math.exp(max(-500, v - scale)) for v in z]
    total = math.fsum(p)
    return valid([v / total for v in p])


def f32(raw):
    fmt = "<" + str(len(raw)) + "f"
    return struct.unpack(fmt, struct.pack(fmt, *raw))


def leaf(tree, z):
    i = 0
    for _ in range(11):
        node = tree[i]
        if len(node) == K:
            return node
        i = node[2] if z[node[0]] <= node[1] else node[3]
    raise ValueError("Too many branches")


def combine(vectors):
    return valid([math.fsum(col) / len(vectors) for col in zip(*vectors, strict=True)])


def forest(trees, raw):
    z = f32(raw)
    return combine([leaf(tree, z) for tree in trees])


def rates(obs, model, memory=None):
    if obs["blocked"]:
        return {t: model["blocked"] for t in (TAGS if memory is not None else TAGS[:4])}
    raw = obs["raw"]
    values = dict(
        bucket=model["buckets"][obs["slot"]],
        ridge=ridge(model["ridge"], raw),
        forest=forest(model["forest"], raw),
    )
    values["hybrid"] = combine([values["ridge"], values["forest"]])
    if memory is not None:
        require(len(memory) == 16 and "memory" in model, "Undated participant inputs")
        values["memory"] = forest(model["memory"], raw + tuple(memory))
        values["tandem"] = combine([values["hybrid"], values["memory"]])
    return values
