from __future__ import annotations

from model.engine.baseline import levels as layer
from model.engine.baseline import prefix
from model.engine.baseline import risk as risk_model
from model.engine.common.artifacts import require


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
    initial, refs = prefix.forecast_with_references(px, parent)
    requested = layer.pair.response(initial, chain, flags, state["base"])
    counts = layer.first_limits(records, launch["request_sender"])
    levels = layer.response(requested, *counts, state)
    require(
        levels["clock_seconds"] == [15, 20, 80]
        and all(levels[k] is v for k, v in layer.SAFE.items()),
        "Invalid shared heads",
    )
    return levels, risk_model.pack(levels["profiles"], refs, risk["counts"])
