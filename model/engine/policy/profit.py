from __future__ import annotations

import math

from model.engine.baseline import payouts as release
from model.engine.common import manifest
from model.engine.common.artifacts import read, require
from model.engine.policy import forest
from model.engine.pricing import execution as market

ROOT = forest.ROOT / "cash"
PLAN = "a438da79336508ecb4bcd8db79750ef938bbf9009d98b4dacf9ee916cbda8251"


def predict(weights, probabilities):
    require(
        len(weights) == len(probabilities) == 7
        and abs(sum(probabilities) - 1.0) < 1e-10
        and all(0 <= p <= 1 for p in (*weights, *probabilities)),
        "Invalid probability law",
    )
    return math.fsum(
        weight * probability
        for weight, probability in zip(weights, probabilities, strict=True)
    )


def load():
    from model.engine.common.manifest import CASH, CASH_AUDIT

    doc = read(ROOT / "model.json", CASH)
    report = read(ROOT / "cash_enabled.json", CASH_AUDIT)
    require(
        doc["parent"] == manifest.POLICY_BUNDLE
        and doc["protocol"] == PLAN
        and doc["cutoff"] == release.selection.CUTOFF
        and doc["latest"] <= doc["cutoff"]
        and not doc["execution_allowed"]
        and not report["execution_allowed"]
        and report["model"] == CASH
        and report["passed"] == doc["passed"]
        and len(doc["table"]) == 4
        and all(
            len(row) == 7 and all(0 <= v <= 1 for v in row) for row in doc["table"]
        ),
        "Unexpected cash model",
    )
    return doc


def project(doc, record):
    from model.engine.common.manifest import CASH

    results = {}
    for stake_index, key in enumerate(market.KEYS):
        if record["v2"]["by_nanoton"][key] is None:
            results[key] = None
        else:
            event_probabilities = [
                record["profiles"][key]["events"][event]
                for event in release.core.EVENTS
            ]
            results[key] = predict(doc["table"][stake_index], event_probabilities)
    return {
        "schema": "ton-v3-cash-table-1",
        "sha256": CASH,
        "p_stressed_positive": results,
        "issued_ns": doc["issued_ns"],
        "weights_precede_launch": record["t0"] * 10**9 >= doc["issued_ns"],
        "experimental": True,
        "execution_allowed": False,
        "trading_signal": False,
        "live_validated": False,
        "passed_historical_screen": doc["passed"],
    }
