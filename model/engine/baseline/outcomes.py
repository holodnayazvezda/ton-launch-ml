"""Transparent scalar evaluation of bounded residual models. Outputs are diagnostics only."""

from __future__ import annotations

import math

from model.engine.common.artifacts import require
from model.engine.pricing.execution import NAMES, SIZES, clamp, log_odds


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
        correction = math.fsum(
            feature * weight for feature, weight in zip(x, fit["w"], strict=True)
        )
    elif kind == "forest":

        def walk(node):
            while isinstance(node, list):
                feature_index, threshold, left, right = node
                node = left if x[feature_index] <= threshold else right
            return node

        correction = math.fsum(walk(node) for node in fit["trees"])
    else:
        raise ValueError("Unknown correction")
    require(math.isfinite(correction), "Invalid correction")
    return clamp(correction, -fit["limit"], fit["limit"])


def shifted(p, change):
    require(0 < p < 1, "Invalid base odds")
    return sigmoid(log_odds(p) + change) if change else p


def base_cash(table, vector, j):
    return math.fsum(
        payout * probability
        for payout, probability in zip(table[j], vector, strict=True)
    )


def money(table, vector, j, change):
    prior = base_cash(table, vector, j)
    return clamp(prior + change, -1.0 - 16_967_256 / SIZES[j], 1.0)
