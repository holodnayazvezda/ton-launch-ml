"""An ordinal forecast with partial pooling across three older Uranus generations.

Only published v3.1 coefficients are evaluated for new contract prefixes.
The age and origin of historical launches enter fitting weights, never the input vector.
"""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

from . import ladder as m
from .core import HOME, TON, encode, iso, read, require, utc
from .market import FULL, market_inputs
from .score import compress, logistic
from .serving import boundary

BASE = HOME / "domain"
PLAN = "4978fef14473c3b51f0db4f6f61fd61e36e616a37283f211f1e9cc030e1c76c2"
SEAL = "6a382d0b58047491158199915d5007c5718b870d46d455d61029b39adc0269bc"
TAGS = ("domain", "decay", "both", "flow")
LEGACY = ("v1", "v2", "v30")
FINAL = utc("2026-12-28")


def plan():
    spec = read(BASE / "plan.json", PLAN)
    require(
        tuple(spec["sizes"]) == m.SIZES
        and tuple(spec["levels"]) == m.LEVELS
        and spec["clock"] == [60, 65, 245]
        and spec["cost"] == m.COST
        and tuple(spec["variants"]) == TAGS
        and set(spec["flow"]) <= set(FULL)
        and set(spec["flow"]).isdisjoint(m.COLUMNS),
        "Wrong partial pooling registration",
    )
    return spec


def columns(tag):
    require(tag in TAGS, "Unregistered domain model")
    return (*m.COLUMNS, *plan()["flow"]) if tag == "flow" else m.COLUMNS


def vector(x, names):
    values = tuple(compress(float(x[k])) for k in names)
    require(all(math.isfinite(a) for a in values), "Bad market feature")
    return values


def normalize(rows):
    clean = []
    scales = []
    for col in zip(*rows, strict=True):
        mu = math.fsum(col) / len(col)
        sd = math.sqrt(math.fsum((v - mu) ** 2 for v in col) / len(col)) if max(col) > min(col) else 1.0
        clean.append(mu)
        scales.append(sd)
    return clean, scales


def age_weight(tag, cutoff, t0):
    require(tag in TAGS and t0 <= cutoff, "Unobserved launch or unknown version")
    return 1.0 if tag == "domain" else 2 ** (-(cutoff - t0) / (45 * 86400))


def validate(model):
    tag = model["tag"]
    dims = len(columns(tag))

    def good(v):
        return len(v) == dims and all(math.isfinite(q) for q in v)

    require(
        model["plan"] == PLAN
        and model["factory"] == m.FACTORY
        and model["execution_allowed"] is False
        and tuple(model["columns"]) == columns(tag)
        and model["latest_available"] <= model["cutoff"] <= FINAL
        and sum(model["domains"].values()) == model["fit_n"]
        and good(model["common"])
        and good(model["center"])
        and good(model["scale"])
        and min(model["scale"]) > 0
        and tuple(j["level"] for j in model["steps"]) == m.LEVELS
        and all(
            good(j["deviation"]) and math.isfinite(j["intercept"]) and math.isfinite(j["barrier"])
            for j in model["steps"]
        )
        and set(model["auxiliary"]) == (set() if tag == "decay" else set(LEGACY))
        and all(
            good(v["slope"])
            and len(v["intercept"]) == len(m.LEVELS)
            and all(math.isfinite(z) for z in v["intercept"])
            for v in model["auxiliary"].values()
        )
        and 0 <= model["max_gradient"] <= 0.003,
        "Corrupt or unconverged ordinal fit",
    )
    return model


def probabilities(model, x, size):
    require(
        x["t0"] >= model["cutoff"] and not x["graduated_60s"] and not x["no_entry"],
        "Not a new eligible observation",
    )
    z = m.normalize(vector(x, model["columns"]), model["center"], model["scale"])
    common = math.fsum(a * b for a, b in zip(z, model["common"], strict=True))
    values = {}
    mass = 1.0
    for step, delta in zip(model["steps"], m.barriers(x, size), strict=True):
        local = math.fsum(a * b for a, b in zip(z, step["deviation"], strict=True))
        score = step["intercept"] + step["barrier"] * delta + common + local
        mass *= logistic(score)
        values[step["level"]] = mass
    return values


def summary(root=None):
    if not root:
        require(bool(SEAL), "Missing domain study")
    directory = Path(root) if root else BASE
    lock = read(directory / "seal.json", None if root else SEAL)
    require(lock["plan"] == PLAN and not lock["execution_allowed"], "Unbound domain study")
    return read(directory / "report.json", lock["report_sha256"])


def load(tag=None, *, root=None):
    report = summary(root)
    choice = tag or report["selected"]
    require(
        choice in TAGS, "No new method met the preset conditions. Specify an explicit study variant."
    )
    directory = Path(root) if root else BASE
    pin = report["models"][choice]
    model = validate(read(directory / "fits" / choice / "model.json", pin))
    require(
        model["tag"] == choice and model["fit_n"] == 22923 and model["cutoff"] == FINAL,
        "Unmatched final study",
    )
    return model, pin


def forecast(prefix, model, pin, *, size_nanoton=TON):
    from .scenario_curve import decision

    boundary(prefix)
    features = market_inputs(prefix)
    m.check_size(size_nanoton)
    validate(model)
    require(
        sha256(encode(model)).hexdigest() == pin and features["t0"] >= model["cutoff"] == FINAL,
        "Wrong model or historical prediction",
    )
    status = decision(prefix, size_nanoton)
    eligible = bool(status["eligible"] and not features["no_entry"] and not features["graduated_60s"])
    return dict(
        jetton=features["jetton"],
        decision=iso(features["t0"] + 60),
        training_cutoff=iso(FINAL),
        execution_allowed=False,
        verified_on_chain=False,
        estimate="quote_not_a_fill",
        version=model["tag"],
        fit_n=model["fit_n"],
        model_sha256=pin,
        status="ok" if eligible else "unavailable",
        size_nanoton=size_nanoton,
        probabilities=probabilities(model, features, size_nanoton) if eligible else None,
    )
