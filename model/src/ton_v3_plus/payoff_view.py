from __future__ import annotations

from tonml.core import digest, read, require

from . import distribution_replay, grid, partition, payoff
from .sources import HOME

OUT = HOME / "payoff"
PIN = "04e281fed2528e5311f019c58023b97e8c592ffff3655185397120f7d2ff57f0"


def load():
    observed = read(OUT / "freeze.json", PIN)
    rule = read(OUT / "design.json", payoff.PLAN)
    forest = distribution_replay.load()
    require(
        observed["plan"] == payoff.PLAN
        and observed["operator"] == digest(payoff.__file__)
        and observed["partition"] == digest(partition.__file__)
        and observed["grid_code"] == digest(grid.__file__)
        and observed["model"] == forest[2]
        and observed["grid"] == grid.RULE
        and rule["time_ns"] <= observed["time_ns"] < rule["future"]["start"] * 10**9
        and not observed["execution_allowed"]
        and not observed["promotion"],
        "Wrong payoff release",
    )
    return forest, grid.load(), observed["time_ns"]
