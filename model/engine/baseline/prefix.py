from __future__ import annotations

import math
import operator
from hashlib import sha256

from model.engine.baseline import activation as trigger_net
from model.engine.baseline import aggregation as envelope
from model.engine.common.artifacts import TON, encode, require
from model.engine.features import sales
from model.engine.features import statistics as numeric
from model.engine.pricing import quotes
from model.engine.pricing import shifts as shift

STAKES = tuple(quotes.KEYS)
ONE = str(TON)


def dot(x, y):
    require(len(x) == len(y), "Wrong layer size")
    return math.fsum(map(operator.mul, x, y))


def ensemble(values, model):
    v = tuple(
        max(-5.0, min(5.0, (a - b) / d))
        for a, b, d in zip(values, model["center"], model["scale"], strict=True)
    )
    require(all(map(math.isfinite, values)), "Non-finite features")
    outputs = []
    for member in model["nets"]:
        h = [
            math.tanh(dot(w, v) + b)
            for w, b in zip(member["hidden"], member["bias"], strict=True)
        ]
        z = [
            dot(w, h) + dot(s, v) + b
            for w, s, b in zip(
                member["out"], member["skip"], member["offset"], strict=True
            )
        ]
        outputs.append(trigger_net.joint("tree", z))
    return envelope.valid(
        tuple(math.fsum(a) / len(outputs) for a in zip(*outputs, strict=True))
    )


def evaluate_tree(x, tree):
    value = tree["intercept"]
    for nodes in tree["trees"]:
        node = nodes[0]
        for _ in range(4):
            if len(node) == 1:
                value += node[0]
                break
            j, t, l, r = node
            node = nodes[l if x[j] <= t else r]
        else:
            raise ValueError("Bad tree depth")
    return trigger_net.sigmoid(value)


def markets(cells, w):
    """Only the 40 unpadded +15 and 44 unpadded market and quote coordinates."""
    anchor = cells[ONE]
    require(
        set(cells) == set(STAKES)
        and all((v is None) == (anchor is None) for v in cells.values()),
        "Different stake panels",
    )
    if anchor is None:
        return {}
    dist = {}
    coords = {}
    for z in STAKES:
        cell = cells[z]
        if not cell["blocked"]:
            coords[z] = (*cell["raw"], *cell["pricing"])
            dist[z] = ensemble(coords[z], w["fixed"])
    delta = 0.0
    if not anchor["blocked"]:
        adaptive = ensemble(anchor["raw"], w["adaptive"])
        delta = shift.difference(
            envelope.summarize(adaptive)["up20_low"],
            envelope.summarize(dist[ONE])["up20_low"],
            False,
        )
    offset = shift.adjustment(delta, w["adjustment"])
    estimates = {}
    for z, prior in dist.items():
        transfer = shift.transform(prior, offset)
        q = envelope.summarize(transfer)
        tree = evaluate_tree(coords[z], w["tree"])
        tilt = 0.25 * shift.difference(tree, q["up20_low"], False)
        base = envelope.summarize(shift.transform(transfer, tilt))["up20_low"]
        ref = {
            "network": q["up20_low"],
            "positive": q["positive_low"],
            "possible": q["up20_high"],
            "severe": q["down20_low"],
            "refused": q["miss"],
            "unsupported": q["unsupported"],
        }
        estimates[z] = (ref, base)
    return estimates


def _stake_profile(stake, cell, estimates, stress, weights, index):
    profile = {
        "status": "unavailable",
        "stake_nanoton": int(stake),
        "transfer": None,
        "market": None,
        "p_confirmed_up20": None,
        "min_out_raw": None,
        "quoted_out_raw": None,
    }
    if cell is None:
        return profile
    profile.update(
        quoted_out_raw=str(cell["quoted_out"]), min_out_raw=str(cell["min_out"])
    )
    if cell["blocked"]:
        profile.update(status="blocked", transfer=0.0, market=0.0, p_confirmed_up20=0.0)
        return profile

    reference, market = estimates[stake]
    terms = (*numeric.terms(reference, market), *stress[index])
    profile.update(
        status="ok",
        transfer=reference["network"],
        market=market,
        p_confirmed_up20=numeric.update(market, terms, weights["coefs"]),
    )
    return profile


def forecast_with_references(payload, model):
    """Reuse the same market estimates for both the prefix and risk heads."""
    prefix, launch, events = sales.closed(payload)
    t0 = launch["activation_utc"]
    require(t0 * 10**9 >= model["issued_ns"], "Launch predates model publication")
    weights = model["weights"]
    cells = quotes.project(launch, events)
    estimates = markets(cells, weights)
    stress = numeric.stress(launch, events, weights["sales"]) if estimates else None
    profiles = {
        stake: _stake_profile(stake, cells[stake], estimates, stress, weights, index)
        for index, stake in enumerate(STAKES)
    }
    references = {stake: detail for stake, (detail, _) in estimates.items()}
    response = {
        "schema": "ton-prefix-response-v1",
        "model": model["id"],
        "token_sha256": sales.tag(launch["account"]),
        "t0": t0,
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "clock_seconds": [15, 20, 80],
        "profiles": profiles,
        "training_until": model["until"],
        "training_age_seconds": t0 - model["until"],
        "conditional_payout": True,
        "requires_wallet_snapshot": False,
        "execution_allowed": False,
        "delivery_verified": False,
        "shadow_only": True,
    }
    return response, references


def forecast(payload, model):
    response, _ = forecast_with_references(payload, model)
    return response
