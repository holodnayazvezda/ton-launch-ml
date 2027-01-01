"""Shadow forecast of persistence across four different full-sale scenarios."""

from __future__ import annotations

import hashlib
import math
import time

import ton_horizon_model as parent
import ton_joint_math as core
from tonml.core import DATA, digest, encode, read, require

HOME = DATA / "ton_fleet/horizons/joint/future"
PLAN = "7799f00144474f9ac967b7afbe7dd1cec33500d7aa98e46b3596e0c2dfa5a477"
CLOCK = "ba9e03f64e5525fe854c3c6f9c3b024e10d96dd36b0b05bb507e3b6adecb9980"
SCHEMA = "ton-patterns-forward-1"
MODELS = ("adjacent_blend", "clayton", "shared", "independent")
AMOUNTS = parent.STAKES
SAFE = {**parent.SAFE, "harvest_allowed": False}


def protocol():
    cfg = read(HOME / "plan.json", PLAN)
    guardian = parent.protocol()
    require(
        cfg["schema"] == SCHEMA
        and cfg["parent"] == CLOCK
        and guardian["scope"] == cfg["scope"]
        and cfg["windows"] == guardian["windows"]
        and tuple(cfg["times"]) == core.TIMES == parent.TIMES
        and tuple(map(str, cfg["stakes"])) == AMOUNTS
        and tuple(cfg["models"]) == MODELS
        and cfg["promotion"] is cfg["execution_allowed"] is False
        and cfg["network_requests"] == 0,
        "Invalid four-clock policy",
    )
    return cfg


def runtime():
    return {
        "program": digest(__file__),
        "probability": digest(core.__file__),
        "parent": digest(parent.__file__),
    }


def domain(mode, param):
    return (
        type(param) in (float, int)
        and math.isfinite(param)
        and (
            (mode == "independent" and param == 0)
            or (mode == "shared" and 0 <= param <= 12 and 4 * param == int(4 * param))
            or (
                mode in ("adjacent_blend", "clayton")
                and param in tuple(i / 40 for i in range(37))
            )
        )
    )


def load(pin):
    require(type(pin) is str and len(pin) == 64, "Joint pin")
    doc = read(HOME / "release.json", pin)
    cfg = protocol()
    state = parent.load(CLOCK)
    require(
        doc["schema"] == SCHEMA
        and doc["plan"] == PLAN
        and doc["parent"] == CLOCK
        and doc["runtime"] == runtime()
        and doc["future"] == cfg["windows"]
        and doc["historic"] == cfg["historic"]
        and doc["tail"] == cfg["tail"]
        and doc["last"] == state["last"] < state["until"] == doc["until"]
        and type(doc["issued_ns"]) is int
        and state["issued_ns"] <= doc["issued_ns"] <= time.time_ns()
        and doc["issued_ns"] < parent.parent.START * parent.parent.NS
        and doc["launches"] == state["launches"]
        and doc["profiles"] == state["profiles"]
        and set(doc["params"]) == set(MODELS)
        and all(domain(k, v) for k, v in doc["params"].items())
        and all(doc[k] == v for k, v in SAFE.items()),
        "Mismatched pattern release",
    )
    return {**doc, "id": pin, "base": state}


def couple(a, b, mode, x):
    if mode == "shared":
        return core.pair(a, b, x)
    if mode == "independent" or x == 0:
        return ((1.0 - a) * (1.0 - b), (1.0 - a) * b, a * (1.0 - b), a * b)
    lo, hi = min(a, b), max(a, b)
    if mode == "adjacent_blend":
        both = lo * ((1 - x) * hi + x)
        small = lo * (1.0 - hi) * (1.0 - x)
    elif mode == "clayton" and lo > 0:
        theta = -math.log(2.0) / math.log(x)
        delta = math.exp(theta * (math.log(lo) - math.log(hi))) * (
            -math.expm1(theta * math.log(hi))
        )
        f = -math.log1p(delta) / theta
        both = lo * math.exp(f)
        small = -lo * math.expm1(f)
    elif mode == "clayton":
        small = both = 0.0
    else:
        raise ValueError("Invalid pair model")
    return (1.0 - hi - small, small + max(b - a, 0.0), small + max(a - b, 0.0), both)


def distribution(p, mode, x):
    require(domain(mode, x), "Unsupported dependence")
    prob = core.validate(p)
    law = [1.0 - prob[0], prob[0]]
    for j in range(3):
        a, b = prob[j : j + 2]
        pair = couple(a, b, mode, x)
        nxt = []
        for i, v in enumerate(law):
            given = i % 2
            d = a if given else 1.0 - a
            for k in range(2):
                nxt.append(v * (pair[2 * given + k] / d) if d else 0.0)
        law = nxt
    return core.check(law, prob)


def profile(row, params):
    s = row["status"]
    raw = row["p_up20"]
    require(
        set(raw) == set(map(str, core.TIMES)) and set(params) == set(MODELS),
        "Incomplete clocks",
    )
    p = [raw[str(t)]["transition"] for t in core.TIMES]
    require(
        (s == "ok" and all(type(x) in (float, int) and 0 < x < 1 for x in p))
        or (s == "blocked" and all(type(x) in (float, int) and x == 0 for x in p))
        or (s == "unavailable" and all(x is None for x in p)),
        "Invalid clock state",
    )
    predictions = {}
    for name in MODELS:
        if s == "unavailable":
            predictions[name] = None
        else:
            law = distribution(p, name, params[name])
            require(s == "blocked" or min(law) > 0, "Impossible path")
            predictions[name] = {"patterns": list(law), "events": core.events(law)}
    return {
        "status": s,
        "stake_nanoton": row["stake_nanoton"],
        "marginals": p,
        "models": predictions,
    }


def project(pred, state):
    require(
        pred["schema"] == parent.SCHEMA
        and pred["model"] == state["parent"] == CLOCK
        and pred["decision_s"] == 15
        and pred["entry_s"] == 20
        and pred["price_cap_bps"] == 500
        and pred["target_percent"] == 20
        and pred["conditional_payout"] is True
        and tuple(pred["exits"]) == core.TIMES
        and type(pred["t0"]) is int
        and pred["t0"] * parent.parent.NS >= state["issued_ns"]
        and all(pred[k] is v for k, v in parent.SAFE.items())
        and set(pred["profiles"]) == set(AMOUNTS),
        "Unsupported timestamp or forecast",
    )
    table = {}
    for k in AMOUNTS:
        row = pred["profiles"][k]
        require(
            type(row["stake_nanoton"]) is int and row["stake_nanoton"] == int(k),
            "Amount mismatch",
        )
        table[k] = profile(row, state["params"])
    return {
        "schema": SCHEMA,
        "model": state["id"],
        "parent": CLOCK,
        "t0": pred["t0"],
        "token_sha256": pred["token_sha256"],
        "clock_sha256": hashlib.sha256(encode(pred)).hexdigest(),
        "exits": list(core.TIMES),
        "profiles": table,
        "conditional_payout": True,
        "entry_s": 20,
        "price_cap_bps": 500,
        "decision_s": 15,
        "target_percent": 20,
        **SAFE,
    }
