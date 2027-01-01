from __future__ import annotations

from hashlib import sha256

from model.engine.baseline import levels as layer
from model.engine.baseline import prefix
from model.engine.baseline import risk as risk_model
from model.engine.common.artifacts import encode, require
from model.engine.features import sales


def estimates(px, weights):
    clean, launch, events = sales.closed(px)
    cells = prefix.quotes.project(launch, events)
    markets = prefix.markets(cells, weights)
    pressure = (
        prefix.numeric.stress(launch, events, weights["sales"]) if markets else None
    )
    cards = {}
    for j, k in enumerate(prefix.STAKES):
        cell = cells[k]
        quoted = floor = market = ref = p = None
        if cell is None:
            status = "unavailable"
        else:
            quoted, floor = str(cell["quoted_out"]), str(cell["min_out"])
            if cell["blocked"]:
                status = "blocked"
                market = ref = p = 0.0
            else:
                status = "ok"
                detail, market = markets[k]
                ref = detail["network"]
                terms = (*prefix.numeric.terms(detail, market), *pressure[j])
                p = prefix.numeric.update(market, terms, weights["coefs"])
        cards[k] = {
            "status": status,
            "stake_nanoton": int(k),
            "quoted_out_raw": quoted,
            "min_out_raw": floor,
            "p_confirmed_up20": p,
            "transfer": ref,
            "market": market,
        }
    return clean, cards, {k: v[0] for k, v in markets.items()}


def shared(px, state, risk, chain, flags, records):
    """Use the original Request and Levels adapters, including issuance checks."""
    parent = state["base"]["base"]
    launch = px["launch"]
    t = launch["activation_utc"]
    require(
        parent["issued_ns"] <= t * 10**9
        and risk["issued_ns"] <= t * 10**9
        and risk["base"] is state
        and risk["parent"] == state["id"],
        "Model applicability",
    )
    clean, cards, refs = estimates(px, parent["weights"])
    initial = {
        "schema": "ton-prefix-response-v1",
        "model": parent["id"],
        "token_sha256": sales.tag(launch["account"]),
        "prefix_sha256": sha256(encode(clean)).hexdigest(),
        "clock_seconds": [15, 20, 80],
        "training_until": parent["until"],
        "training_age_seconds": t - parent["until"],
        "t0": t,
        "profiles": cards,
        "conditional_payout": True,
        "requires_wallet_snapshot": False,
        "execution_allowed": False,
        "delivery_verified": False,
        "shadow_only": True,
    }
    requested = layer.pair.response(initial, chain, flags, state["base"])
    counts = layer.first_limits(records, launch["request_sender"])
    levels = layer.response(requested, *counts, state)
    require(
        levels["clock_seconds"] == [15, 20, 80]
        and all(levels[k] is v for k, v in layer.SAFE.items()),
        "Invalid shared heads",
    )
    return levels, risk_model.pack(levels["profiles"], refs, risk["counts"])
