"""Fit and seal the routing operator using only the training subset."""

import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import (
    arrivals_audit,
    arrivals_design,
    arrivals_fit,
    arrivals_math,
    arrivals_view,
    distribution,
    flow_fit,
    partition,
    payoff_check,
    phase_check,
    phase_math,
    reserve_fit,
)
from . import route_core as core
from . import route_design as d
from .sources import check_write

PLAN = "e869f907a42bf23517d4f2c9fc39b3601f0d8d077d00a0deb345e2b32155cc86"


def spec():
    item = read(d.PLAN, PLAN)
    require(
        item["code"] == digest(d.__file__)
        and tuple(item["arms"]) == d.ARMS
        and item["process"] == arrivals_audit.PIN
        and item["series"] == arrivals_fit.COUNTS
        and item["flow"] == phase_check.PIN
        and item["payout"] == payoff_check.PIN
        and item["reserve"] == reserve_fit.INPUT,
        "Changed source",
    )
    return item


def flags(tapes):
    external = np.array(
        [any(85 <= s < 245 and c == 0 for s, c in v) for v in tapes], bool
    )
    creator = ~external & np.array(
        [any(85 <= s < 245 and c == 1 for s, c in v) for v in tapes], bool
    )
    return external, creator


def smooth(event, condition):
    return float((np.sum(event & condition) + 0.5) / (np.sum(condition) + 1))


def operators():
    param = arrivals_audit.weights()["params"]
    kernel = arrivals_math.kernel(param["beta"], arrivals_design.END)
    rates = np.repeat(
        np.asarray(param["rate"], float), np.diff(arrivals_design.BINS), axis=0
    )
    grid = np.arange(len(rates))[:, None] >= 5
    types = np.arange(3)[None, :]
    return [
        list(phase_math.survival(kernel, rates, grid & (types < limit)))
        for limit in (1, 2)
    ]


def make():
    p = spec()
    seqs, rows = arrivals_fit.load()
    tapes = seqs["recent"]
    train = reserve_fit.input_rows()[0]
    forest, baseline, _ = payoff_check.load()
    y = forest[0]["states"]
    require(len(train) == len(tapes) == len(y) == 847, "Missing observations")
    external, creator = flags(tapes)
    for i, (r, a, b) in enumerate(zip(train, rows["recent"], y, strict=True)):
        require(
            all(r[k] == v for k, v in a.items())
            and r["day"] < "2026-12-28"
            and r["label"] is not None
            and r["net"] == b[2][0]
            and bool(r["flow"][0]) == bool(external[i])
            and all(
                r["grid"][j] == [(mask >> bit) & 1 for bit in range(6)]
                for j, (_, mask) in enumerate(b)
            ),
            "Temporal or identity mismatch",
        )
    h = np.array([v["label"][3] for v in train], bool)
    quiet = ~external & ~creator
    require(not (h & quiet).any() and np.sum(h) == 41, "Unexplained reserve change")

    def ids(q):
        return np.flatnonzero(q).tolist()

    e, a = operators()
    op = {
        "other": e,
        "any": a,
        "classes": list(
            map(ids, (quiet, creator & ~h, creator & h, external & ~h, external & h))
        ),
        "global": [smooth(h, external), smooth(h, creator)],
        "constant": [],
        "conversion": [],
        "winners": [],
    }
    for j in range(len(partition.SIZES)):
        pos = np.asarray([u[j][0] > 0 for u in y])
        op["conversion"].append([smooth(pos, ~h), smooth(pos, h)])
        op["constant"].append(smooth(pos, np.ones(len(y), bool)))
        op["winners"].append([ids(pos & role) for role in (quiet, creator, external)])
    prefixes = [[v for v in seq if v[0] < 80] for seq in tapes]
    scores = np.array(
        [
            core.all_arms(op, forest[0], baseline[0], r["x"], seq)
            for r, seq in zip(train, prefixes, strict=True)
        ]
    )
    old = arrivals_view.load()
    require(
        scores.shape == (847, 4, len(d.ARMS))
        and all(
            abs(core.intensity(op, s)[0] - arrivals_view.probability(old, s)) < 1e-12
            for s in prefixes
        ),
        "Reconstruction",
    )
    ns = read(d.FREEZE)["time_ns"] if d.FREEZE.exists() else time.time_ns()
    require(p["time_ns"] <= ns < p["future"]["start"] * 10**9, "Late registration")
    return {
        "time_ns": ns,
        "code": digest(__file__),
        "engine": digest(core.__file__),
        "recursion": digest(arrivals_view.__file__),
        "forest": digest(distribution.__file__),
        "plan": PLAN,
        "op": op,
        "cuts": np.quantile(scores, 0.9, method="higher", axis=0).tolist(),
        "execution_allowed": False,
        "promotion": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    with threadpool_limits(limits=1):
        output = make()
        if d.FREEZE.exists():
            flow_fit.close(output, read(d.FREEZE))
            print("verified", digest(d.FREEZE))
        else:
            print(check_write(d.FREEZE, encode(output, pretty=True)))
        print([len(x) for x in output["op"]["classes"]], output["op"]["conversion"])
