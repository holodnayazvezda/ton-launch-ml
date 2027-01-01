"""CPU-only outcome probabilities for four fixed exit times. No execution logic."""

from __future__ import annotations

import hashlib
import time

import ton_horizon_math as mathcore
import ton_levels_release as parent
from tonml.core import DATA, digest, encode, read, require

HOME = DATA / "ton_fleet/horizons/future"
PLAN = "5152a1e58681b5a2031767b73e4bef77380830151646fd24d7a32f174611fbe1"
LEVELS = "90edd4389709cb74971e9261c5329a17417287fb06fdce0f67ff1643798e70fd"
SCHEMA = "ton-first15-terminal-clocks-v1"
TIMES = (50, 80, 140, 200)
OUTPUTS = ("unchanged", "direct", "transition")
STAKES = tuple(map(str, mathcore.features.STAKES))
SAFE = {
    "delivery_verified": False,
    "promotion": False,
    "execution_allowed": False,
    "shadow_only": True,
    "training": False,
    "network_requests": 0,
}


def protocol():
    plan = read(HOME / "plan.json", PLAN)
    hours = read(DATA / "ton_fleet/prospective/plan.json", parent.FORECAST_PLAN)
    require(
        plan["scope"] == parent.FORECAST_PLAN
        and plan["parent"] == LEVELS
        and plan["windows"] == hours["windows"]
        and tuple(plan["times"]) == TIMES
        and tuple(map(str, plan["stakes"])) == STAKES
        and tuple(t for t in TIMES if t != 80) == mathcore.TIMES
        and all(plan[k] == v for k, v in SAFE.items() if k != "shadow_only"),
        "Wrong terminal clock protocol",
    )
    return plan


def runtime():
    return {
        "model": digest(__file__),
        "formula": digest(mathcore.__file__),
        "features": digest(mathcore.features.__file__),
        "parent": digest(parent.__file__),
    }


def load(pin):
    require(type(pin) is str and len(pin) == 64, "Missing release pin")
    doc = read(HOME / "release.json", pin)
    plan = protocol()
    state = parent.load(LEVELS)
    require(
        doc["schema"] == SCHEMA
        and doc["plan"] == PLAN
        and doc["parent"] == state["id"]
        and doc["fit"] == plan["train"]
        and doc["scores"] == plan["scores"]
        and doc["prices"] == plan["prices"]
        and doc["runtime"] == runtime()
        and doc["until"] == state["until"] > doc["last"]
        and type(doc["issued_ns"]) is int
        and state["issued_ns"] <= doc["issued_ns"] <= time.time_ns()
        and doc["issued_ns"] < parent.START * parent.NS
        and doc["launches"] == 9888
        and doc["future"] == plan["windows"]
        and doc["profiles"] == 30937
        and all(doc[k] == v for k, v in SAFE.items()),
        "Different terminal release",
    )
    for t in mathcore.TIMES:
        layer = doc["weights"][str(t)]
        require(set(layer) == set(OUTPUTS[1:]), "Unexpected calibration")
        for arm, w in layer.items():
            mathcore.project(0.1, 100_000_000, 1, 1, w, t, arm)
    return {**doc, "id": pin, "base": state}


def table(v, n, b, weights):
    p = v["p_confirmed_up20"]
    stake = v["stake_nanoton"]
    status = v["status"]
    require(
        type(stake) is int
        and str(stake) in STAKES
        and (
            (status == "ok" and type(p) in (float, int) and 0 < p < 1)
            or (status == "blocked" and type(p) in (float, int) and p == 0)
            or (status == "unavailable" and p is None)
        ),
        "Unsupported forecast",
    )
    result = {}
    for t in TIMES:
        values = {}
        for arm in OUTPUTS:
            if t == 80 or arm == "unchanged" or status != "ok":
                values[arm] = p
            else:
                values[arm] = mathcore.project(
                    p, stake, n, b, weights[str(t)][arm], t, arm
                )
        result[str(t)] = values
    return {"stake_nanoton": stake, "status": status, "p_up20": result}


def project(pred, model):
    require(
        pred["schema"] == parent.model.MODE
        and pred["clock_seconds"] == [15, 20, 80]
        and pred["levels"] == model["parent"] == LEVELS
        and pred["conditional_payout"] is True
        and all(pred[k] is v for k, v in parent.model.SAFE.items())
        and type(pred["t0"]) is int
        and pred["t0"] * parent.NS >= model["issued_ns"]
        and set(pred["profiles"]) == set(STAKES),
        "Unsupported prior or launch before release",
    )
    n, b = pred["first_buyers"], pred["small_minimum"]
    parent.model.coordinates(n, b)
    forecasts = {}
    for k in STAKES:
        cell = pred["profiles"][k]
        require(int(k) == cell["stake_nanoton"], "Wrong amount")
        forecasts[k] = table(cell, n, b, model["weights"])
    return {
        "schema": SCHEMA,
        "model": model["id"],
        "parent": LEVELS,
        "t0": pred["t0"],
        "token_sha256": pred["token_sha256"],
        "levels_sha256": hashlib.sha256(encode(pred)).hexdigest(),
        "prefix_sha256": pred["prefix_sha256"],
        "chain_sha256": pred["chain_sha256"],
        "decision_s": 15,
        "entry_s": 20,
        "price_cap_bps": 500,
        "exits": list(TIMES),
        "target_percent": 20,
        "conditional_payout": True,
        "profiles": forecasts,
        **SAFE,
    }


def forecast(pair, rows, t0, model):
    require(
        type(t0) is int and t0 * parent.NS >= model["issued_ns"],
        "Launch before clock release",
    )
    return project(parent.model.forecast(pair, rows, t0, model["base"]), model)
