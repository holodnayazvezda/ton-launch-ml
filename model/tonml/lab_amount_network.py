"""Portable inference for the conditional, four-amount, 30 second study."""

from __future__ import annotations

import math

from . import lab_early_quotes as prices
from . import lab_multisize_fit as fitting
from . import trigger_net as net
from .core import require

AMOUNTS = prices.AMOUNTS
KEYS = prices.AMOUNT_KEYS
ZEROES = (0.0,) * 16
PRIMARY = "network"
SINGLE = "one_ton"
METHODS = (SINGLE, "marginal", "separate", "shared", PRIMARY)


def pooled(cell):
    values = prices.vector(cell)
    require(
        values is not None and len(values) == 44 and all(map(math.isfinite, values)),
        "Invalid price vector",
    )
    return (*values, *((0.0,) * 12))


def predict(cell, stake, model, experience=None):
    """No contextual cash score without an eligible participant snapshot."""
    require(type(stake) is int and stake in AMOUNTS, "Untrained amount")
    if cell is None:
        return None
    require(
        type(cell["blocked"]) is bool and cell["pricing"][0] == math.log(stake / prices.TON),
        "Different order size",
    )
    if cell["blocked"]:
        # Blocked quotes have zero confirmed lower moves, no probability of a realized fill.
        return {
            "network": 0.0,
            "severe": 0.0,
            "positive": 0.0,
            "unsupported": None,
            "refused": None,
            "possible": None,
            "signed": 0.0 if experience is not None else None,
            "marginal": 0.0,
            "separate": 0.0,
            "shared": 0.0,
        }
    pooled_meta = model["common"]
    z = fitting.normalize({"inputs": pooled(cell)}, pooled_meta)
    members = [net.joint("tree", net.raw("tree", z, w)) for w in model["nets"]]
    require(len(members) == len(net.SEEDS), "Missing member")
    probabilities = net.v.summarize(
        [math.fsum(t) / len(members) for t in zip(*members, strict=True)]
    )
    arm = model["arms"][str(stake)]
    market = fitting.normalize({"inputs": net.row(cell, ZEROES)}, arm["market"])
    money = None
    if experience is not None:
        features = fitting.normalize({"inputs": net.row(cell, experience)}, arm["cash"])
        money = fitting.one_score(arm["signed"], features, 0)
    out = {
        "marginal": arm["market"]["marginal"],
        "shared": fitting.one_score(model["shared"], z[:44], AMOUNTS.index(stake)),
        "separate": fitting.one_score(arm["separate"], market, 0),
        "network": probabilities["up20_low"],
        "severe": probabilities["down20_low"],
        "positive": probabilities["positive_low"],
        "possible": probabilities["up20_high"],
        "refused": probabilities["miss"],
        "unsupported": probabilities["unsupported"],
        "signed": money,
    }
    require(
        all(v is None or math.isfinite(v) and 0 <= v <= 1 for v in out.values()),
        "Invalid interval or share",
    )
    return out
