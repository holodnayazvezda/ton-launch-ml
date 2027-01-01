"""Fitted probabilities of future order flow. The trading rule is not used."""

from __future__ import annotations

import gzip
import json
import math
from hashlib import sha256

from tonml.core import digest, encode, read, require

from . import grid, partition, second, second_view
from .sources import HOME

OUT = HOME / "demand"
LOCK = "3cbc622a469589a2b3cf6d7cd2b4f171f6697a14feaf605f759cc8d81476db5e"
SAMPLE = "ef4699ec9f6e9a4a28559583a0d2b220050477ac0997cc3e7a24ad574ce433c3"


def study():
    q = read(OUT / "design.json", LOCK)
    slots = read(second.T / "future_plan.json", second_view.PLAN)
    require(
        q["future"]["slots"] == slots["slots"][-2:] and q["grid"] == grid.RULE,
        "Different study",
    )
    return q


def sample():
    raw = (OUT / "evidence.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == SAMPLE, "Input bytes")
    q = json.loads(gzip.decompress(raw))
    s = q["splits"]
    require(
        q["protocol"] == LOCK
        and {n: len(r) for n, r in s.items()}
        == {"recent": 847, "old": 1053, "early": 1, "late": 606},
        "Bad sample",
    )
    return s


def forecast(fit, x):
    require(len(x) == 8 and all(map(math.isfinite, x)), "Bad features")
    return {
        "grid": partition.view(fit, x),
        "flow": {k: second.probability(v, x) for k, v in fit["flow"].items()},
    }


def fit_ridge(x, y):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    n = len(x)
    hits = int(y.sum())
    params = None
    require(
        n > 0
        and y.shape == (n,)
        and x.shape == (n, 8)
        and np.isin(y, [0.0, 1.0]).all(),
        "Design shape",
    )
    if 0 < hits < n:
        mean, sd = x.mean(axis=0), x.std(axis=0)
        sd[sd < 1e-10] = 1
        z = np.clip((x - mean) / sd, -5, 5)

        def loss(b):
            u = b[0] + z @ b[1:]
            error = expit(u) - y
            value = (np.logaddexp(0.0, u) - y * u).sum() + 5.0 * (b[1:] @ b[1:])
            jac = np.r_[error.sum(), z.T @ error + 10.0 * b[1:]]
            return value, jac

        opt = minimize(loss, np.zeros(9), method="BFGS", jac=True, tol=1e-8)
        require(float(np.abs(opt.jac).max()) <= 1e-5, "Flow convergence")
        params = {"coef": opt.x.tolist(), "mean": mean.tolist(), "std": sd.tolist()}
    return {
        "constant": (hits + 0.5) / (n + 1),
        "n": n,
        "hits": hits,
        "logistic": params,
    }


def fit_one(train, targets):
    import numpy as np

    rows = [r for r in train if r["flow"] is not None]
    flow_x = np.asarray([r["x"] for r in rows], float)
    flow_y = np.asarray([r["flow"] for r in rows], float)
    flow = {}
    for i, k in enumerate(targets):
        v = fit_ridge(flow_x, flow_y[:, i])
        proba = [second.probability(v, r["x"]) for r in rows]
        v["q90"] = float(np.quantile(proba, 0.9, method="higher"))
        flow[k] = v
    x = np.asarray([r["x"] for r in train], float)
    y = np.asarray([r["grid"] for r in train], float)
    require(y.shape == (len(train), 4, 6), "Age80 label shape")
    controls = {
        str(stake): {
            field: fit_ridge(x, y[:, j, i]) for i, field in enumerate(partition.FIELDS)
        }
        for j, stake in enumerate(partition.SIZES)
    }
    return {
        "n": len(train),
        "issuers": len({r["g"] for r in train}),
        "sizes": list(partition.SIZES),
        "controls": controls,
        "flow": flow,
    }


def train(splits):
    from threadpoolctl import threadpool_limits

    spec = study()
    require(set(splits) == {"old", "recent", "early"}, "Training partitions")
    out = {}
    with threadpool_limits(limits=1):
        for k, parts in spec["arms"].items():
            rows = [r for part in parts for r in splits[part]]
            require(all(r["day"] < "2026-12-28" for r in rows), "Late examples")
            out[k] = fit_one(rows, spec["targets"])
    grid_model = grid.load()[0]
    gap = 0.0
    for r in splits["recent"]:
        a = partition.view(grid_model, r["x"])
        b = partition.view(out["recent"], r["x"])
        gap = max(
            gap,
            max(abs(u - a[k][field]) for k, v in b.items() for field, u in v.items()),
        )
    require(gap < 1e-11, "Grid was not reproduced")
    return out, gap


def freeze(issued):
    splits = sample()
    late = splits.pop("late")
    models, gap = train(splits)
    when = study()["future"]["start"]
    require(study()["time_ns"] <= issued < when * 10**9, "Freeze missed")
    return {
        "design": LOCK,
        "sample": SAMPLE,
        "time_ns": issued,
        "code": digest(__file__),
        "grid_code": digest(grid.__file__),
        "partition_code": digest(partition.__file__),
        "signal": digest(second.__file__),
        "arms": models,
        "baseline_gap": gap,
        "forecast": sha256(
            encode([{k: forecast(m, r["x"]) for k, m in models.items()} for r in late])
        ).hexdigest(),
        "execution_allowed": False,
        "promotion": False,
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
