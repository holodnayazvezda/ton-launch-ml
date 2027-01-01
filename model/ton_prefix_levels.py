"""First per-participant buy limit, an isolated addition to the Prefix request observer."""

from __future__ import annotations

import math
from hashlib import sha256

import ton_prefix_request as pair
from tonml.core import encode, require

MODE = "ton-prefix-first-limits-v1"
SAFE = {**pair.SAFE, "promotion": False, "training": False}


def coordinates(n, b):
    require(type(n) is type(b) is int and 0 <= b <= n < 1000, "Limit counts")
    return n / (n + 2), (2 * b - n) / (n + 2)


def shift(prob, n, b, weights):
    x, y = coordinates(n, b)
    require(
        type(prob) in (float, int)
        and 0 <= prob <= 1
        and len(weights) == 2
        and all(
            type(v) in (int, float) and math.isfinite(v) and abs(v) < 30
            for v in weights
        ),
        "Invalid numerical correction",
    )
    if n == 0 or prob in (0, 1):
        return prob
    d = weights[0] * x + weights[1] * y
    if d == 0:
        return prob
    odds = math.exp(max(-math.log(3), min(math.log(3), d)))
    return prob * odds / (1 - prob + prob * odds)


def first_limits(transactions, issuer):
    """The input is ordered and includes failures. Never replace a first request by a fill."""
    buyers = {}
    require(isinstance(issuer, str) and issuer, "Missing issuer")
    for tx in transactions:
        if tx["operation"] != "buy" or tx["terms"] != "decoded":
            continue
        actor = tx["request_owner"]
        limit = tx["min_out"]
        require(
            type(actor) is str
            and actor
            and isinstance(tx["sender"], str)
            and actor.upper() == tx["sender"].upper()
            and type(limit) is int
            and limit >= 0,
            "Malformed request",
        )
        key = actor.upper()
        if key != issuer.upper():
            buyers.setdefault(key, limit <= 1)
    return len(buyers), sum(buyers.values())


def response(pred, n, b, model):
    require(
        pred["schema"] == pair.MODE
        and all(pred[k] is v for k, v in pair.SAFE.items())
        and pred["clock_seconds"] == [15, 20, 80]
        and pred["adjustment"] == model["parent"]
        and pred["conditional_payout"] is True
        and pred["t0"] * 10**9 >= model["issued_ns"],
        "Changed source or pre-release launch",
    )
    coordinates(n, b)
    profiles = {}
    for s, c in pred["profiles"].items():
        q = c["p_confirmed_up20"]
        require(
            c["stake_nanoton"] == int(s)
            and (
                (c["status"] == "unavailable" and q is None)
                or (c["status"] == "blocked" and q == 0)
                or (c["status"] == "ok" and type(q) in (float, int) and 0 < q < 1)
            ),
            "Invalid request outcome",
        )
        profiles[s] = {
            **c,
            "requests": q,
            "p_confirmed_up20": shift(q, n, b, model["weights"])
            if c["status"] == "ok"
            else q,
        }
    require(
        set(profiles) == {"100000000", "500000000", "1000000000", "2000000000"},
        "Size coverage",
    )
    return {
        **pred,
        "schema": MODE,
        "levels": model["id"],
        "first_buyers": n,
        "small_minimum": b,
        "pair_sha256": sha256(encode(pred)).hexdigest(),
        "profiles": profiles,
        **SAFE,
    }


def forecast(factory_pair, rows, t0, model):
    import ton_ml_indexed as idx
    from tonml.lab_first15_probe import closed_prefix

    # Independently compare the ordered prefix against the released parent.
    payload, ids = closed_prefix(factory_pair, rows, t0)
    launch = payload["launch"]
    ordered = idx.chain(rows, launch["account"])
    require(
        len(ids) == len(ordered) == len(rows)
        and [[idx.number(r["lt"]), idx.hexhash(r["hash"])] for r in ordered] == ids,
        "Request order",
    )
    parent = pair.forecast(factory_pair, rows, t0, model["base"])
    require(
        parent["chain_sha256"] == sha256(encode(ids)).hexdigest()
        and parent["prefix_sha256"] == sha256(encode(payload)).hexdigest(),
        "Parent projection",
    )
    n, b = first_limits(
        (idx.transaction(r, t0) for r in ordered), launch["request_sender"]
    )
    return response(parent, n, b, model)
