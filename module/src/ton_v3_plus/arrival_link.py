"""Learn an economic grid from time-separated, fully observed prior arrivals."""

from __future__ import annotations

import gzip
import json
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require, utc

from . import arrival_link_design as d
from . import arrivals_fit as base
from . import arrivals_math as ma
from . import flow_fit, grid, partition
from .sources import check_write

PLAN = "7ae6d04cc06c4f270c9e1c04eaf8e107dcecacb4a5f9cda486966d760a5b8989"
PRIOR = "333582403f0cf21bdbba258c89996fa0677fbb95faf57191de539c4e77f840d3"
ARMS = ("base", "external", "all", "process")


def learn_prior(rows):
    require(digest(d.EVIDENCE) == PRIOR, "Prior data changed")
    prior = json.loads(gzip.decompress(d.EVIDENCE.read_bytes()))
    require(
        prior["plan"] == PLAN
        and prior["sample"] == d.m.SAMPLE
        and prior["max_exit"] < utc("2026-11-28"),
        "Late flow",
    )
    tapes = [
        tape
        for r, tape in zip(rows, prior["counts"], strict=True)
        if r["flow"] is not None
    ]
    counts = ma.series(tapes, 245)
    labels = [r["flow"][0] for r in rows if r["flow"] is not None]
    require(
        len(tapes) == 1052 and np.array_equal(counts[:, 85:, 0].sum(1) > 0, labels),
        "Prior cohort",
    )
    design, y = base.design(counts)
    w = np.column_stack([base.solve(design, y[:, i])[0] for i in range(3)])
    beta = w[5:].reshape(3, 3, 3)
    return {
        "rate": (w[:5] / 60).tolist(),
        "beta": beta.tolist(),
        "max_utc": prior["max_exit"],
        "n": len(tapes),
        "radius": float(abs(np.linalg.eigvals(beta.sum(1))).max()),
    }


def inputs(model, seqs):
    counts = ma.series(seqs, 80)
    time = np.asarray(model["rate"])
    beta = np.asarray(model["beta"])
    cols = []
    for i in range(3):
        # The target event in the recursion is always the new channel 0.
        order = np.roll(np.arange(3), -i)
        cfg = {"rate": time[:, order], "beta": beta[order][:, :, order]}
        cols.append(ma.predict(ma.compile_kernel(cfg), counts[:, :, order]))
    return np.column_stack(cols)


def features(x, arrival, arm):
    require(len(x) == 8 and len(arrival) == 3 and arm in ARMS, "Bad link dimensions")
    p = list(map(float, arrival))
    return {"base": x, "external": x + p[:1], "all": x + p, "process": p}[arm]


def fit_grid(train, arrivals, arm):
    xx = [features(r["x"], w, arm) for r, w in zip(train, arrivals, strict=True)]
    y = np.asarray([r["grid"] for r in train], float)
    require(y.shape == (847, 4, 6) and np.isin(y, [0.0, 1.0]).all(), "Missing stake")
    out = {}
    for j, k in enumerate(partition.SIZES):
        heads = {}
        for i, name in enumerate(partition.FIELDS):
            label = y[:, j, i]
            if 0 < label.sum() < len(label):
                q = flow_fit.fit(
                    [
                        {"x": x, "y": {"event": v}, "f": {}}
                        for x, v in zip(xx, label, strict=True)
                    ],
                    "event",
                    [],
                )
                heads[name] = {
                    "center": q["center"],
                    "scale": q["scale"],
                    "coef": q["coef"],
                }
            else:
                heads[name] = {
                    "constant": float((label.sum() + 0.5) / (len(label) + 1))
                }
        out[str(k)] = heads
    return out


def predict(params, xs, arrivals, arm):
    from scipy.special import expit

    n = len(xs)
    x = np.asarray([features(x, w, arm) for x, w in zip(xs, arrivals, strict=True)])
    if not n:
        return np.empty((0, 4, 6))
    result = np.zeros((n, 4, 6), float)
    for j, k in enumerate(partition.SIZES):
        heads = params[str(k)]
        for i, name in enumerate(partition.FIELDS):
            f = heads[name]
            if "constant" in f:
                result[:, j, i] = f["constant"]
            else:
                z = flow_fit.normalized(
                    x, np.asarray(f["center"]), np.asarray(f["scale"])
                )
                result[:, j, i] = expit(f["coef"][0] + z @ f["coef"][1:])
        for row in result[:, j, :]:
            p = partition.project(dict(zip(partition.FIELDS, row, strict=True)))
            row[:] = [p[f] for f in partition.FIELDS]
    require(
        np.isfinite(result).all()
        and result.min() >= -1e-12
        and result.max() <= 1 + 1e-12,
        "Invalid grid",
    )
    return result


def compare_old(xs, observed):
    old = grid.load()[0]
    expected = np.zeros_like(observed)
    for i, x in enumerate(xs):
        g = partition.view(old, x)
        for j, k in enumerate(partition.SIZES):
            expected[i, j] = [g[str(k)][name] for name in partition.FIELDS]
    gap = float(np.max(abs(expected - observed)))
    require(gap < 1e-9, "Changed economic control")
    return gap


def freeze():
    conf = read(d.RULE, PLAN)
    tapes, samples = base.load()
    early = learn_prior(samples["old"])
    train = samples["recent"]
    require(
        all("2026-12-13" <= r["day"] < "2026-12-28" for r in train)
        and len(train) == 847,
        "Time split",
    )
    seqs = [[v for v in seq if v[0] < 80] for seq in tapes["recent"]]
    probabilities = inputs(early, seqs)
    xs = [r["x"] for r in train]
    terms = {}
    quantiles = {}
    gap = None
    for arm in ARMS:
        terms[arm] = fit_grid(train, probabilities, arm)
        out = predict(terms[arm], xs, probabilities, arm)
        if arm == "base":
            gap = compare_old(xs, out)
        quantiles[arm] = float(np.quantile(out[:, 2, 0], 0.90, method="higher"))
    issued = read(d.MODEL)["time_ns"] if d.MODEL.exists() else time.time_ns()
    require(
        conf["time_ns"] <= issued < conf["future"]["start"] * 10**9, "Freeze missed"
    )
    return {
        "time_ns": issued,
        "code": digest(__file__),
        "engine": digest(ma.__file__),
        "logistic": digest(flow_fit.__file__),
        "solver": digest(base.__file__),
        "prior": PRIOR,
        "process": early,
        "q90": quantiles,
        "terms": terms,
        "plan": PLAN,
        "max_control_error": gap,
        "promotion": False,
        "execution_allowed": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    with threadpool_limits(limits=1):
        output = freeze()
    print(
        check_write(d.MODEL, encode(output, pretty=True)),
        output["max_control_error"],
        output["process"]["radius"],
    )
