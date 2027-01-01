"""One family of UTC frequency corrections, trained once."""

import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import (
    arrivals_audit,
    arrivals_fit,
    exposure_audit,
    exposure_fit,
    phase_check,
    phase_math,
)
from . import day_design as d
from . import day_math as m
from .sources import check_write

PLAN = "64dfe6e354bbec45c922eb608b7d125028a319b62e9c4efb7adb613162142b95"


def make():
    spec = read(d.PLAN, PLAN)
    require(
        spec["code"] == digest(d.__file__)
        and spec["flow"] == phase_check.PIN
        and spec["inventory"] == exposure_audit.PIN
        and spec["cap"] == d.CAP
        and spec["hawkes"] == arrivals_audit.PIN,
        "Incorrect clocks",
    )
    seqs, base = arrivals_fit.load()
    phase = phase_check.load()
    y = phase["classes"]
    exposures = exposure_fit.load()["recent"]
    seq = seqs["recent"]
    rows = base["recent"]
    require(
        len(rows) == len(exposures) == len(seq) == len(y) == 847
        and all(r["day"] < "2026-12-28" for r in rows),
        "Training boundaries",
    )
    w, totals = m.balance([v["day"] for v in rows])
    process = m.point_process(seq, w)
    x = np.array([v["x"] for v in rows])
    control = m.multinomial(x, y, w)
    inventory = m.multinomial(np.column_stack((x, exposures)), y, w)
    op = phase_math.operator(process)
    demand = m.demands(process, x, [[v for v in path if v[0] < 80] for path in seq])
    ns = read(d.FREEZE)["time_ns"] if d.FREEZE.exists() else time.time_ns()
    require(
        spec["time_ns"] <= ns < spec["future"]["start"] * 10**9,
        "Registration after forecast",
    )
    return {
        "code": digest(__file__),
        "engine": digest(m.__file__),
        "time_ns": ns,
        "plan": PLAN,
        "process": process,
        "operator": op,
        "control": control,
        "inventory": inventory,
        "w": w.tolist(),
        "counts": totals,
        "effective": float(w.sum() ** 2 / (w @ w)),
        "demand_q90": np.quantile(demand, 0.9, axis=0, method="higher").tolist(),
        "execution_allowed": False,
        "promotion": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    with threadpool_limits(limits=1):
        info = make()
        print(check_write(d.FREEZE, encode(info, pretty=True)), info["effective"])
