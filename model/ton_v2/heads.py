"""Transparent scalar evaluation of bounded residual models. Outputs are diagnostics only."""

from __future__ import annotations

import math

from tonml.core import require

from .market import NAMES, SIZES, clamp, fm, log_odds


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    u = math.exp(x)
    return u / (1 + u)


def delta(fit, x):
    kind = fit["kind"]
    if kind == "prior":
        return 0.0
    if kind == "ridge":
        require(len(fit["w"]) == len(x) == len(NAMES), "Ridge dimension")
        correction = math.fsum(v * w for v, w in zip(x, fit["w"], strict=True))
    elif kind == "forest":

        def walk(node):
            while isinstance(node, list):
                col, edge, yes, no = node
                node = yes if x[col] <= edge else no
            return node

        correction = math.fsum(walk(node) for node in fit["trees"])
    else:
        raise ValueError("Unknown correction")
    require(math.isfinite(correction), "Invalid correction")
    return clamp(correction, -fit["limit"], fit["limit"])


def shifted(p, change):
    require(0 < p < 1, "Invalid base odds")
    return sigmoid(log_odds(p) + change) if change else p


def odds(v, name):
    require(len(v) == 7 and all(0 < p < 1 for p in v), "Base mass")
    if name == "gain":
        return v[5] + v[6]
    if name == "down":
        return v[2] / (v[2] + v[3])
    if name == "miss":
        return v[0] / (v[0] + v[2] + v[3] + v[4])
    if name == "small":
        return v[4] / (v[2] + v[3] + v[4])
    raise ValueError("Unknown event")


def revised(v, offsets):
    """Leave the unsupported class alone. Scale robust gain only with total gain."""
    fm.validate(v)
    if not any(offsets.values()):
        return list(v)
    old = v[5] + v[6]
    gain = shifted(old, offsets.get("gain", 0.0))
    if gain >= 1 - v[1]:
        gain = 1 - v[1] - 1e-12
    other = 1 - v[1] - gain
    miss = other * shifted(odds(v, "miss"), offsets.get("miss", 0.0))
    small = (other - miss) * shifted(odds(v, "small"), offsets.get("small", 0.0))
    bad = (other - miss - small) * shifted(odds(v, "down"), offsets.get("down", 0.0))
    good = v[6] if old == gain else v[6] * (gain / old)
    result = [
        miss,
        v[1],
        bad,
        other - miss - small - bad,
        small,
        v[5] if old == gain else gain - good,
        good,
    ]
    if old == gain and not offsets.get("miss") and not offsets.get("small"):
        result[0] = v[0]
        result[4] = v[4]
        result[3] = v[2] + v[3] - result[2]
    fm.validate(result)
    return result


def base_cash(table, vector, j):
    return math.fsum(a * b for a, b in zip(table[j], vector, strict=True))


def money(table, vector, j, change):
    prior = base_cash(table, vector, j)
    return clamp(prior + change, -1.0 - 16_967_256 / SIZES[j], 1.0)
