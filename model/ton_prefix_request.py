"""Two local request fields augment TON Prefix. No stateful memory, service calls or orders."""

from __future__ import annotations

import math
from hashlib import sha256

from tonml.core import encode, require

MODE = "ton-prefix-request-pair-v1"
SAFE = {
    "shadow_only": True,
    "execution_allowed": False,
    "delivery_verified": False,
    "requires_wallet_snapshot": False,
}


def shift(prob, zero, fraction, weights):
    require(
        type(prob) in (float, int)
        and 0 <= prob <= 1
        and type(zero) is bool
        and type(fraction) in (float, int)
        and 0 <= fraction <= 1
        and len(weights) == 2
        and all(
            type(z) in (float, int) and math.isfinite(z) and abs(z) < 30
            for z in weights
        ),
        "Calibration input",
    )
    if prob == 0 or prob == 1 or (not zero and not fraction):
        return prob
    x = weights[0] * zero + weights[1] * fraction
    odds = math.exp(max(-math.log(3), min(math.log(3), x)))
    return prob * odds / (1 - prob + prob * odds)


def counters(rows, t0, account, ids):
    import ton_ml_indexed as idx

    require(0 < len(rows) < 1000 and len(rows) == len(ids), "Request inventory")
    ordered = idx.chain(rows, account)
    require(
        len(ordered) == len(rows)
        and [[idx.number(r["lt"]), idx.hexhash(r["hash"])] for r in ordered] == ids,
        "Unexpected chain order",
    )
    first = ordered[0]
    require(
        first["now"] == t0
        and idx.number(first["prev_trans_lt"]) == 0
        and idx.successful(first)
        and idx.opcode(first["in_msg"]) == idx.INIT_MEME,
        "Missing activation",
    )
    init = idx.request_details(first["in_msg"])
    zero = init["query_id"] == 0
    failed = set()
    accepted = set()
    for r in ordered:
        require(
            t0 <= r["now"] < t0 + 15
            and r["account"] == account
            and r["emulated"] is False
            and r["finality"] == "finalized",
            "Foreign, late or non-finalized transaction",
        )
        tx = idx.transaction(r, t0)
        if tx["operation"] != "buy":
            continue
        actor = tx["sender"]
        if idx.trade(r, tx) is not None:
            require(type(actor) is str, "Missing executed buyer")
            accepted.add(actor.upper())
        elif tx["terms"] == "decoded":
            require(
                type(actor) is str and tx["request_owner"] == actor, "Missing buyer"
            )
            failed.add(actor.upper())
    return zero, len(failed - accepted), len(failed)


def response(base, chain, flags, model):
    zero, miss, failed = flags
    require(
        type(zero) is bool
        and type(miss) is type(failed) is int
        and 0 <= miss <= failed
        and base["schema"] == "ton-prefix-response-v1"
        and all(base[k] is v for k, v in SAFE.items())
        and base["clock_seconds"] == [15, 20, 80]
        and base["conditional_payout"] is True
        and base["model"] == model["prefix"]
        and base["t0"] * 10**9 >= model["issued_ns"],
        "Origin model applicability",
    )
    fraction = miss / max(1, failed)
    profiles = {}
    for s in ("100000000", "500000000", "1000000000", "2000000000"):
        p = base["profiles"][s]
        q = p["p_confirmed_up20"]
        require(
            p["stake_nanoton"] == int(s)
            and (
                (p["status"] == "ok" and type(q) in (float, int) and 0 < q < 1)
                or (p["status"] == "blocked" and q == 0)
                or (p["status"] == "unavailable" and q is None)
            ),
            "Unsupported quote",
        )
        updated = (
            shift(q, zero, fraction, model["weights"]) if p["status"] == "ok" else q
        )
        profiles[s] = {
            "stake_nanoton": int(s),
            "status": p["status"],
            "prefix": q,
            "p_confirmed_up20": updated,
            "min_out_raw": p["min_out_raw"],
            "quoted_out_raw": p["quoted_out_raw"],
        }
    return {
        "schema": MODE,
        "t0": base["t0"],
        "prefix_sha256": base["prefix_sha256"],
        "chain_sha256": chain,
        "base_model": base["model"],
        "adjustment": model["id"],
        "zero_query": zero,
        "unfilled_buyers": miss,
        "rejected_buyers": failed,
        "clock_seconds": [15, 20, 80],
        "token_sha256": base["token_sha256"],
        "training_age_seconds": base["training_age_seconds"],
        "conditional_payout": True,
        "profiles": profiles,
        **SAFE,
    }


def forecast(pair, rows, t0, model):
    """Reconstruct the only allowed prefix from the exact finalized response."""
    import ton_prefix
    from tonml.lab_first15_probe import closed_prefix

    payload, ids = closed_prefix(pair, rows, t0)
    base = ton_prefix.forecast(payload, model["base"])
    count = counters(rows, t0, payload["launch"]["account"], ids)
    return response(base, sha256(encode(ids)).hexdigest(), count, model)
