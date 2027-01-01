"""Fitted probabilities of future order flow. The trading rule is not used."""

from __future__ import annotations

import math

from tonml.core import digest, read, require

from . import grid, partition, second, second_view
from .sources import HOME

OUT = HOME / "demand"
LOCK = "401ce0250ad9b6b1c828377c67479e76a5cee8ab235e1155a8007f0aacdb734b"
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
