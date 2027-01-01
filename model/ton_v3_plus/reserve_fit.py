"""Smoothed ordinal regression of net reserve pressure. Never uses the path after +80 to predict."""

from __future__ import annotations

import gzip
import json
import math
import sys
import time
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import demand_model as m
from . import grid, ordinal_core, partition, reserve_features, second
from . import reserve_design as d
from .sources import check_write

PLAN = "fc36be44c845afd625d984bae42eaea004eca1e463711c0b0d06bcbc60c38cfc"
INPUT = "0d1b682d8730bec8ce0ea6f5ed018a3e9aa4f09c4bf3fae8e62e37a757978c13"


def input_rows():
    raw = d.ROWS.read_bytes()
    require(
        sha256(raw).hexdigest() == INPUT and digest(d.RULE) == PLAN, "Reserve tables"
    )
    a = json.loads(gzip.decompress(raw))
    require(
        a["engine"] == digest(reserve_features.__file__) and a["design"] == PLAN,
        "Reserve source",
    )
    return a["rows"]["train"], a["rows"]["test"]


def objective(theta, z, y):
    matrix = theta.reshape(6, -1)
    a = matrix[:, 0]
    b = matrix[:, 1:]
    diffs = np.diff(b, axis=0)
    logits = a + z @ b.T
    residual = expit(logits) - y
    f = (
        (np.logaddexp(logits, 0.0) - y * logits).sum()
        + (np.logaddexp(a, 0.0) - 0.5 * a).sum()
        + 5.0 * ((b * b).sum() + (diffs * diffs).sum())
    )
    slope = residual.T @ z + 10.0 * b
    slope[1:] += 10.0 * diffs
    slope[:-1] -= 10.0 * diffs
    v = np.column_stack((residual.sum(0) + expit(a) - 0.5, slope))
    return float(f), v.ravel()


def ordinal(x, y):
    n = len(x)
    mean = x.mean(0)
    sd = x.std(0)
    sd[sd < 1.0e-10] = 1.0
    z = np.clip((x - mean) / sd, -5, 5)
    guess = np.zeros((6, 1 + z.shape[1]))
    guess[:, 0] = np.log((y.sum(0) + 0.5) / (n - y.sum(0) + 0.5))
    result = minimize(
        objective,
        guess.ravel(),
        args=(z, y),
        method="BFGS",
        jac=True,
        tol=1.0e-7,
        options={"maxiter": 500},
    )
    require(np.max(np.abs(result.jac)) < 1e-5, "Ordered fit failed")
    out = result.x.reshape(6, -1)
    return {
        "center": mean.tolist(),
        "scale": sd.tolist(),
        "intercept": [out[:, 0].tolist()],
        "slopes": out[:, 1:].tolist(),
    }


def build(train):
    keep = [r for r in train if r["label"] is not None]
    require(
        len(keep) == 847 and all(r["day"] < "2026-12-28" for r in keep),
        "Non-historical sample",
    )
    x = np.array([r["x"] + r["series"] for r in keep], float)
    y = np.array([r["label"] for r in keep], float)
    require(
        x.shape == (len(keep), 18)
        and y.shape == (len(keep), 6)
        and (np.diff(y, axis=1) <= 0).all(),
        "Input shape",
    )
    result = {
        "independent": [m.fit_ridge(x[:, :8], v) for v in y.T],
        "pooled": ordinal(x[:, :8], y),
        "series": ordinal(x, y),
        "hits": y.sum(0).astype(int).tolist(),
    }
    return result


def predict(params, parent, x, series):
    single = [second.probability(f, x) for f in params["independent"]]
    pooled = ordinal_core.descending(ordinal_core.linear(params["pooled"], x, 0))
    extended = ordinal_core.descending(
        ordinal_core.linear(params["series"], x + series, 0)
    )
    old = partition.view(parent, x)["1000000000"]["positive"]
    return {
        "constant": [p["constant"] for p in params["independent"]],
        "independent": single,
        "pooled": pooled,
        "series": extended,
        "profit": old,
    }


def freeze(issued):
    train, later = input_rows()
    spec = read(d.RULE, PLAN)
    parent = grid.load()[0]
    with threadpool_limits(limits=1):
        params = build(train)

        def forecasts(rows):
            return [predict(params, parent, r["x"], r["series"]) for r in rows]

        early = forecasts(train)
        head = forecasts(later)
    thresholds = {
        k: float(
            np.quantile(
                [r[k] if k == "profit" else r[k][3] for r in early],
                0.9,
                method="higher",
            )
        )
        for k in ("independent", "pooled", "series", "profit")
    }
    require(
        all(math.isfinite(v) for v in thresholds.values())
        and spec["time_ns"] <= issued < spec["future"]["start"] * 10**9,
        "Freeze failed",
    )
    result = {
        "time_ns": issued,
        "plan": PLAN,
        "inputs": INPUT,
        "code": digest(__file__),
        "engine": digest(ordinal_core.__file__),
        "features": digest(reserve_features.__file__),
        "params": params,
        "thresholds": thresholds,
        "predictions": sha256(encode(head)).hexdigest(),
        "execution_allowed": False,
        "promotion": False,
    }
    return result, head


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    doc, rows = freeze(read(d.MODEL)["time_ns"] if d.MODEL.exists() else time.time_ns())
    print(check_write(d.HEAD, gzip.compress(encode(rows), mtime=0)))
    print(check_write(d.MODEL, encode(doc, pretty=True)), doc["thresholds"])
