"""Conditional Poisson likelihood with a closed-form probability for the hidden gap."""

from __future__ import annotations

import gzip
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import arrivals_design as d
from . import arrivals_math as ma
from . import demand_view, second
from .sources import check_write

PLAN = "49ad91debcc7c79c2536531079998b2f9e381bf16ae4de93729b7dc959587ac5"
COUNTS = "b735606b31b071984070ca9a381420a786159297d25adcc73a2e11f507d2ca58"
LABELS = ("constant", "recent_age", "immigration", "ridge", "process", "half")


def load():
    conf = read(d.DESIGN, PLAN)
    require(
        digest(d.INPUT) == COUNTS and digest(d.__file__) == conf["code"],
        "Time or sequence drift",
    )
    doc = json.loads(gzip.decompress(d.INPUT.read_bytes()))
    require(
        doc["plan"] == PLAN and doc["inputs"] == d.m.SAMPLE == conf["data"],
        "Wrong source",
    )
    return doc["counts"], d.m.sample()


def design(all_counts):
    n = len(all_counts)
    require(all_counts.shape == (n, d.END, 3), "Full histories for training only")
    r = np.exp(-1 / np.asarray(d.SCALES))
    h = np.zeros((n, 3, 3))
    out = []
    for t in range(d.END):
        if t >= d.START:
            block = np.zeros((n, 5))
            block[:, np.searchsorted(d.BINS[1:], t, side="right")] = 1 / 60.0
            out.append(np.column_stack((block, h.reshape(n, 9))))
        h = r * h + (1 - r) * all_counts[:, t, :, None]
    return np.vstack(out), all_counts[:, d.START :].transpose(1, 0, 2).reshape(-1, 3)


def solve(x, target):
    # The likelihood uses a sum over all seconds for exposure, but only
    # seconds with nonzero arrivals contribute logarithms.
    count = int(target.sum())
    observed = target > 0
    hit = x[observed]
    y = target[observed].astype(float)
    exposure = x.sum(axis=0)
    exposure[:5] += 1.0  # one minute of prior observation
    scale = max(1, count)

    def loss(b):
        mu = hit @ b
        v = (
            exposure @ b
            - y @ np.log(mu)
            - 0.5 * np.log(b[:5]).sum()
            + 5.0 * (b[5:] @ b[5:])
        )
        g = exposure - hit.T @ (y / mu)
        g[:5] -= 0.5 / b[:5]
        g[5:] += 10 * b[5:]
        return v / scale, g / scale

    start = np.r_[(0.5 + 60 * (x[:, :5].T @ target)) / exposure[:5], np.repeat(0.01, 9)]
    result = minimize(
        loss,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=[(1e-12, None)] * 5 + [(0, None)] * 9,
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 5000, "maxls": 80},
    )
    b = result.x
    g = np.where((b == 0) & (result.jac > 0), 0, result.jac)
    err = float(np.abs(g).max())
    require(
        np.isfinite(b).all() and err < 1e-5 and (b[:5] > 0).all() and b.min() >= 0,
        "Non-stationary count fit",
    )
    return b, {
        "arrivals": count,
        "iterations": int(result.nit),
        "projected_gradient": err,
    }


def group(x):
    if x[0] == 0:
        return 0
    elapsed = round(x[5] * 80)
    require(1 <= elapsed <= 80 and abs(x[5] * 80 - elapsed) < 1e-9, "Age of last buy")
    return 1 if elapsed <= 10 else 2 if elapsed <= 30 else 3


def fit(rows, seqs):
    require(
        len(rows) == len(seqs) == 847
        and all(r["flow"] is not None and r["day"] < "2026-12-28" for r in rows),
        "Training only",
    )
    labels = np.array([r["flow"][0] for r in rows])
    counts = ma.series(seqs, d.END)
    require(
        np.array_equal(labels, (counts[:, d.BUY :, 0].sum(1) > 0).astype(int)),
        "Target mismatch",
    )
    x, target = design(counts)
    b = []
    quality = []
    for j in range(3):
        model, stats = solve(x, target[:, j])
        b.append(model)
        quality.append(stats)
    coefficients = np.column_stack(b)
    beta = coefficients[5:].reshape(3, 3, 3)
    interaction = beta.sum(axis=1)
    groups = np.array([group(r["x"]) for r in rows])
    rates = []
    for j in range(4):
        sel = groups == j
        rates.append(float((labels[sel].sum() + 0.5) / (sel.sum() + 1)))
    params = {
        "rate": (coefficients[:5] / 60).tolist(),
        "beta": beta.tolist(),
        "radius": float(abs(np.linalg.eigvals(interaction)).max()),
        "age_rates": rates,
        "constant": float((labels.sum() + 0.5) / (len(labels) + 1)),
        "training": len(rows),
        "arrivals": quality,
    }
    data = forecast(params, [r["x"] for r in rows], counts[:, : d.START])
    params["q90"] = {
        k: float(np.quantile(data[:, i], 0.9, method="higher"))
        for i, k in enumerate(LABELS)
    }
    return params


def forecast(params, rows_x, counts):
    require(
        counts.shape == (len(rows_x), d.START, 3),
        "Full history cannot enter prediction",
    )
    logistic = demand_view.params()[0]
    info = ma.compile_kernel(params)
    our = ma.predict(info, counts)
    before = np.array([second.probability(logistic, x) for x in rows_x])
    age = [params["age_rates"][group(x)] for x in rows_x]
    data = np.column_stack(
        (
            np.full(len(rows_x), params["constant"]),
            age,
            np.full(len(rows_x), -np.expm1(-info[0])),
            before,
            our,
            (before + our) * 0.5,
        )
    )
    require(
        data.shape == (len(rows_x), len(LABELS))
        and np.isfinite(data).all()
        and np.all((0 <= data) & (data <= 1)),
        "Malformed process output",
    )
    return data


def freeze():
    conf = read(d.DESIGN, PLAN)
    tapes, samples = load()
    params = fit(samples["recent"], tapes["recent"])
    ts = read(d.MODEL)["time_ns"] if d.MODEL.exists() else time.time_ns()
    require(conf["time_ns"] <= ts < conf["future"]["start"] * 10**9, "Fit after trial")
    return {
        "time_ns": ts,
        "code": digest(__file__),
        "engine": digest(ma.__file__),
        "inputs": COUNTS,
        "plan": PLAN,
        "reference": demand_view.FIT,
        "params": params,
        "execution_allowed": False,
        "promotion": False,
    }


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("No API")

    sys.addaudithook(offline)
    with threadpool_limits(limits=1):
        output = freeze()
    print(check_write(d.MODEL, encode(output, pretty=True)))
    print("radius", output["params"]["radius"], output["params"]["arrivals"])
