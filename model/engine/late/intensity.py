"""Fitted probabilities of future order flow. The trading rule is not used."""

from __future__ import annotations

import math

from model.engine.common.artifacts import digest, read, require
from model.engine.common.identifiers import HOME
from model.engine.late import eligibility as second
from model.engine.late import outcomes as grid
from model.engine.late import probabilities as partition
from model.engine.late import validation as second_view

OUT = HOME / "demand"
LOCK = "39c95f7c10c2bc0c0d0a97442cbd595983163f4d7eab51034fab9638a374594d"
SAMPLE = "ef4699ec9f6e9a4a28559583a0d2b220050477ac0997cc3e7a24ad574ce433c3"


def study():
    q = read(OUT / "design.json", LOCK)
    slots = read(second.T / "future_plan.json", second_view.PLAN)
    require(
        q["future"]["slots"] == slots["slots"][-2:] and q["grid"] == grid.RULE,
        "Different study",
    )
    return q


def forecast(fit, x):
    require(len(x) == 8 and all(map(math.isfinite, x)), "Bad features")
    return {
        "grid": partition.view(fit, x),
        "flow": {k: second.probability(v, x) for k, v in fit["flow"].items()},
    }


def load(pin):
    b = read(OUT / "fit.json", pin)
    spec = study()
    second_view.verify()
    require(
        b["design"] == LOCK
        and b["sample"] == SAMPLE
        and b["code"] == digest(__file__)
        and b["signal"] == digest(second.__file__)
        and b["partition_code"] == digest(partition.__file__)
        and b["grid_code"] == digest(grid.__file__)
        and b["time_ns"] < spec["future"]["start"] * 10**9
        and not b["execution_allowed"]
        and not b["promotion"],
        "Wrong flow model",
    )
    return b
