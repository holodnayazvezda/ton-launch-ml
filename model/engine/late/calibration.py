from __future__ import annotations

from model.engine.common.artifacts import digest, read, require
from model.engine.common.identifiers import HOME
from model.engine.late import forest as distribution_replay
from model.engine.late import outcomes as grid
from model.engine.late import payoff
from model.engine.late import probabilities as partition

OUT = HOME / "payoff"
PIN = "3b9feca1c0a74903598d0da30af39dfeaa91b8b7e69ecd59e58efe000d787f98"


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
