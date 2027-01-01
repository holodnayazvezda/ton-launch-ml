"""Portable 1.5x tilt of the averaged confirmed-upside joint probability."""

from __future__ import annotations

import math

from . import lab_amount_network as api
from .core import require

FACTOR = 1.5


def transform(joint):
    """Tilt confirmed +20% mass and normalize the entire canonical distribution."""
    api.net.v.valid(joint)
    weighted = [
        p * (FACTOR if flags[2] else 1.0)
        for p, flags in zip(joint, api.net.v.MATRIX, strict=True)
    ]
    total = math.fsum(weighted)
    return api.net.v.valid(tuple(p / total for p in weighted))


def _pooled(cell, model):
    basis = api.fitting.normalize({"inputs": api.pooled(cell)}, model["common"])
    members = [
        api.net.joint("tree", api.net.raw("tree", basis, w)) for w in model["nets"]
    ]
    require(len(members) == len(api.net.SEEDS), "Missing ensemble member")
    marginal_joint = tuple(
        math.fsum(column) / len(members) for column in zip(*members, strict=True)
    )
    return basis, api.net.v.valid(marginal_joint)


def _compatible(cell, stake, model, experience, basis, rates):
    arm = model["arms"][str(stake)]
    market = api.fitting.normalize(
        {"inputs": api.net.row(cell, api.ZEROES)}, arm["market"]
    )
    money = None
    if experience is not None:
        features = api.fitting.normalize(
            {"inputs": api.net.row(cell, experience)}, arm["cash"]
        )
        money = api.fitting.one_score(arm["signed"], features, 0)
    out = {
        "marginal": arm["market"]["marginal"],
        "shared": api.fitting.one_score(
            model["shared"], basis[:44], api.AMOUNTS.index(stake)
        ),
        "separate": api.fitting.one_score(arm["separate"], market, 0),
        "network": rates["up20_low"],
        "severe": rates["down20_low"],
        "positive": rates["positive_low"],
        "possible": rates["up20_high"],
        "refused": rates["miss"],
        "unsupported": rates["unsupported"],
        "signed": money,
    }
    require(
        all(v is None or math.isfinite(v) and 0 <= v <= 1 for v in out.values()),
        "Invalid interval or share",
    )
    return out


def predict(cell, stake, model, experience=None):
    """Predict with the same public keys as the uncalibrated amount network."""
    require(type(stake) is int and stake in api.AMOUNTS, "Untrained amount")
    if cell is None:
        return None
    require(
        type(cell["blocked"]) is bool
        and cell["pricing"][0] == math.log(stake / api.prices.TON),
        "Different order size",
    )
    if cell["blocked"]:
        return api.predict(cell, stake, model, experience)
    basis, joint = _pooled(cell, model)
    return _compatible(
        cell, stake, model, experience, basis, api.net.v.summarize(transform(joint))
    )
