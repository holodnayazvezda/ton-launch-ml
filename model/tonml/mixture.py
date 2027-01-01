"""Prequential combinations of six first-minute TON forecasters.

Probability combinations are diagnostics for the same simulated 1 TON quote.
Fitting only consumes previously issued out-of-time probabilities.
"""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

from . import domain, multihead, price, price_control, price_guard, size_curve
from .core import END, HOME, TON, encode, iso, read, require
from .market import market_inputs
from .score import logistic
from .serving import boundary

BASE = HOME / "mixture"
PLAN = "ff68e95c6cf2ca3fbf32c4fb00cb86e1e14a5e626c7f49be9b313c8a6d7514bb"
SEAL = "ebd3991f6697fcacc4b50e3f88dd9567dda514c3597fcdd368ab4a51cb88a34e"
COMPONENTS = ("flow", "bends", "curve", "plain", "shared", "residual")
METHODS = ("uniform", "pooled", "conditional", "recent")
LEVELS = (0, 20, 50, 100, 300)
PRIOR = 0.1
RIDGE = 16
HALF = 45
DAILY = 64
N = len(COMPONENTS)
EQUAL = (1 / N,) * N
FINAL = domain.FINAL


def design():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["inputs"]
        == dict(
            size=size_curve.SEAL,
            flow=domain.SEAL,
            net=multihead.SEAL,
            issue=price_guard.ISSUE,
            purge=END,
        )
        and doc["clock"] == [60, 65, 245]
        and doc["stake"] == TON
        and doc["cost"] == multihead.m.COST
        and tuple(doc["levels"]) == LEVELS
        and tuple(doc["components"]) == COMPONENTS
        and tuple(doc["variants"]) == METHODS
        and doc["prior"] == PRIOR
        and doc["ridge"] == RIDGE
        and doc["half_life"] == HALF
        and doc["cap"] == DAILY
        and doc["execution_allowed"] is False,
        "Unregistered combination method",
    )
    return doc


def limited(x):
    return min(1 - 1e-15, max(1e-15, x))


def logit(q):
    p = limited(q)
    return math.log(p) - math.log1p(-p)


def ordered(values):
    require(
        len(values) == len(LEVELS)
        and 1 + 1e-12 >= values[0] >= values[1] >= values[2] >= values[3] >= values[4] > 0,
        "Invalid nested probabilities",
    )
    return tuple(map(limited, values))


def steps(values):
    return tuple(limited(p / q) for p, q in zip(values, (1.0, *values[:-1]), strict=True))


def matrices(probs):
    require(
        set(probs) == set(COMPONENTS) and all(set(x) == set(LEVELS) for x in probs.values()),
        "Cannot combine different outcomes",
    )
    direct = tuple(ordered([probs[tag][k] for k in LEVELS]) for tag in COMPONENTS)
    return tuple(zip(*direct, strict=True)), tuple(zip(*(steps(v) for v in direct), strict=True))


def simplex(w):
    require(
        len(w) == N
        and all(type(q) in (float, int) and math.isfinite(q) and 0 < q < 1 for q in w)
        and abs(math.fsum(w) - 1) < 1e-12,
        "Invalid mixture weights",
    )


def validate(model):
    require(
        model["plan"] == PLAN
        and model["execution_allowed"] is False
        and model["cutoff"] <= FINAL
        and model["cutoff"] % 86400 == 0
        and 0 <= model["n"] <= 9886
        and (
            (not model["n"] and model["latest"] is None)
            or model["n"]
            and model["latest"] <= model["cutoff"]
        )
        and len(model["conditional"]) == len(model["shifts"]) == len(LEVELS)
        and all(math.isfinite(b) for b in model["shifts"]),
        "Not a mature mixture",
    )
    for w in [model["pooled"], *model["conditional"]]:
        simplex(w)
    return model


def pool(rows, weights):
    return tuple(math.fsum(q * p for q, p in zip(row, weights, strict=True)) for row in rows)


def cumulative(probabilities):
    out = []
    mass = 1.0
    for p in probabilities:
        mass *= limited(p)
        out.append(mass)
    return ordered(out)


def combine(direct, conditional, model):
    shared = ordered(pool(direct, model["pooled"]))
    stage = cumulative(
        math.fsum(q * p for q, p in zip(r, w, strict=True))
        for r, w in zip(conditional, model["conditional"], strict=True)
    )
    corrected = cumulative(
        logistic(logit(p) + a) for p, a in zip(steps(shared), model["shifts"], strict=True)
    )
    scores = (ordered(pool(direct, EQUAL)), shared, stage, corrected)
    return {
        method: dict(zip(LEVELS, values, strict=True))
        for method, values in zip(METHODS, scores, strict=True)
    }


def release(root=None):
    base = BASE if root is None else Path(root)
    require(root is not None or SEAL, "No mixture release")
    manifest = read(base / "seal.json", SEAL if root is None else None)
    require(manifest["plan"] == PLAN and not manifest["execution_allowed"], "Incorrect mixture lock")
    return base, manifest


def report(root=None):
    folder, meta = release(root)
    return read(folder / "report.json", meta["report"])


def weights(root=None):
    design()
    folder, info = release(root)
    doc = validate(read(folder / "model.json", info["model"]))
    require(doc["cutoff"] == FINAL and doc["n"] == 9886, "Wrong final mixture")
    return doc, info["model"]


def load(root=None):
    model, model_pin = weights(root)
    return dict(
        model=model,
        pin=model_pin,
        curve=price_control.frozen(price_guard.issued()),
        bends=size_curve.load("bends"),
        **{tag: multihead.load(tag) for tag in multihead.TAGS},
    )


def forecast(prefix, bundle):
    boundary(prefix)
    features = market_inputs(prefix)
    model = bundle["model"]
    require(
        features["t0"] >= model["cutoff"]
        and sha256(encode(model, pretty=True)).hexdigest() == bundle["pin"],
        "Invalid mixture version",
    )
    out = dict(
        jetton=features["jetton"],
        t0=features["t0"],
        decision=iso(features["t0"] + 60),
        training_cutoff=iso(model["cutoff"]),
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        model_sha256=bundle["pin"],
        count=model["n"],
        amount_nanoton=TON,
        age_entry=65,
        age_exit=245,
        execution_allowed=False,
        verified_on_chain=False,
        cost_nanoton=multihead.m.COST,
    )
    result = size_curve.forecast(prefix, bundle["bends"], amounts=(TON,))
    if result["status"] != "ok" or not result["amounts"][0]["eligible"]:
        return dict(out, status="unavailable")
    observed = price_control.predict(prefix, bundle["curve"])
    probs = dict(
        curve={k: observed["curve"][price.column(TON, k)] for k in LEVELS},
        flow=domain.probabilities(bundle["plain"]["flow"], features, TON),
        bends={int(k): v["p"] for k, v in result["amounts"][0]["targets"].items()},
    )
    for name in multihead.TAGS:
        scored = multihead.forecast(prefix, bundle[name], amounts=(TON,))
        require(
            scored["prefix_sha256"]
            == out["prefix_sha256"]
            == observed["prefix_sha256"]
            == result["prefix_sha256"]
            and not scored["execution_allowed"]
            and scored["method"] == name,
            "Wrong mixture observation",
        )
        probs[name] = scored["amounts"][0]["probabilities"]
    return dict(out, status="ok", components=probs, probabilities=combine(*matrices(probs), model))
