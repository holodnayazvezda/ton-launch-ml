"""Calibrate nothing further. Derive and seal the operator from existing training fits."""

import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import (
    arrivals_audit,
    arrivals_fit,
    distribution_replay,
    grid_replay,
    payoff_check,
)
from . import phase_design as d
from . import phase_math as f
from .sources import check_write

PLAN = "99a78b538d2650d772b5ac7ee228c37982979a37186fe0e67367ed1110d60c1a"


def make():
    spec = read(d.PLAN, PLAN)
    process = arrivals_audit.weights()
    data, rows = arrivals_fit.load()
    forest, _, _ = payoff_check.load()
    require(
        spec["code"] == digest(d.__file__)
        and spec["process"] == arrivals_audit.PIN
        and spec["series"] == arrivals_fit.COUNTS
        and spec["forest"] == distribution_replay.PIN
        and spec["payoff"] == payoff_check.PIN
        and spec["arms"] == list(d.ARMS),
        "Version mismatch",
    )
    series = data["recent"]
    y = forest[0]["states"]
    x = rows["recent"]
    features = grid_replay.inputs()[0]
    require(
        len(x) == len(series) == len(y) == 847,
        "Expected full later-stage training cohort",
    )
    for seq, row, z, m in zip(series, x, y, features, strict=True):
        require(
            row["x"] == m[0]
            and row["net"] == z[2][0]
            and bool(row["flow"][0]) == any(t >= 85 and role == 0 for t, role in seq)
            and all(
                row["grid"][j] == [(mask >> bit) & 1 for bit in range(6)]
                for j, (_, mask) in enumerate(z)
            ),
            "Training misalignment",
        )
    codes = [f.label(seq) for seq in series]
    require(set(codes) == set(range(5)), "Training flow support")
    op = f.operator(process["params"])
    ns = read(d.FREEZE)["time_ns"] if d.FREEZE.exists() else time.time_ns()
    require(
        process["time_ns"] <= spec["time_ns"] <= ns < spec["future"]["start"] * 10**9,
        "Phase timestamp",
    )
    return {
        "code": digest(__file__),
        "engine": digest(f.__file__),
        "time_ns": ns,
        "plan": PLAN,
        "classes": codes,
        "counts": np.bincount(codes, minlength=5).tolist(),
        "operator": op,
        "promotion": False,
        "execution_allowed": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    with threadpool_limits(limits=1):
        output = make()
        print(check_write(d.FREEZE, encode(output, pretty=True)), output["counts"])
