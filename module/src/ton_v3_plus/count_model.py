"""Truncated Taylor coefficients of the discrete branching PGF. All tail mass retained."""

from __future__ import annotations

import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import arrivals_audit, ordinal_core, second
from . import arrivals_design as a
from . import arrivals_fit as base
from . import arrivals_math as ma
from . import count_design as d
from . import demand_model as m
from .sources import check_write

PLAN = "ebf29fb8503ac8fc1cc17d823937fced90e18aeb86bac593ed7b2b3bc08e1f43"
ARMS = ("base", "process", "half")


def pgf_exp(log_series):
    # If G(z)=exp(A(z)), equate coefficients in G'=A'G. G_n only
    # requires A_0..A_n. No approximation in low degrees due to truncation.
    a = np.asarray(log_series, float)
    require(
        a.ndim >= 1
        and a.shape[-1] == d.LIMIT
        and np.isfinite(a).all()
        and (a[..., 0] <= 1e-12).all()
        and (a[..., 1:] >= 0).all(),
        "Not a Poisson log generating function",
    )
    g = np.zeros_like(a, dtype=float)
    g[..., 0] = np.exp(a[..., 0])
    c = np.arange(d.LIMIT)
    for n in range(1, d.LIMIT):
        g[..., n] = (g[..., n - 1 :: -1] * (a[..., 1 : n + 1] * c[1 : n + 1])).sum(
            axis=-1
        ) / n
    require(
        (g >= 0).all() and (g.sum(axis=-1) <= 1 + 1e-11).all(),
        "Negative remaining mass",
    )
    return g


def compile_counts(params):
    k = ma.kernel(params["beta"], a.END)
    t = a.END - a.START
    coeff = np.zeros((t, 3, d.LIMIT))
    for j in reversed(range(t)):
        descendant = np.einsum("lxy,lyc->xc", k[: t - 1 - j], coeff[j + 1 :])
        g = pgf_exp(descendant)
        if j + a.START >= a.BUY:
            # Add the parent itself if it is an external buy in [85,245).
            g[0, 1:] = g[0, :-1].copy()
            g[0, 0] = 0.0
        coeff[j] = g
        # Children of independent Poisson arrivals use log G = rate*(g-1).
        coeff[j, :, 0] -= 1
    mu = np.repeat(np.asarray(params["rate"]), np.diff(a.BINS), axis=0)
    bias = np.einsum("ty,tyc->c", mu, coeff)
    parent = np.stack(
        [
            np.einsum("txy,tyc->xc", k[a.START - age - 1 : a.END - age - 1], coeff)
            for age in range(a.START)
        ]
    )
    b, z = ma.compile_kernel(params)
    require(
        abs(bias[0] + b) < 1e-12 and np.max(np.abs(parent[:, :, 0] + z)) < 1e-12,
        "Count-zero mismatch",
    )
    return bias, parent


def distribution(compiled, counts):
    require(
        counts.ndim == 3
        and counts.shape[1:] == (a.START, 3)
        and counts.dtype.kind in "iu"
        and (counts >= 0).all(),
        "Incompatible input",
    )
    bias, parent = compiled
    v = pgf_exp(bias + np.einsum("nai,aic->nc", counts, parent))
    tail = np.maximum(0.0, 1 - v.sum(axis=1))
    result = np.column_stack((v, tail))
    require(
        (result >= 0).all() and (abs(result.sum(axis=1) - 1) <= 1e-11).all(),
        "Mass loss",
    )
    return result


def direct(models, x):
    return ordinal_core.descending([second.probability(q, x) for q in models])


def predict(models, xs, prefix):
    require(len(xs) == len(prefix) and len(models) == len(d.AT), "Wrong count rows")
    prior = arrivals_audit.weights()["params"]
    counts = ma.series(prefix, a.START)
    pmf = distribution(compile_counts(prior), counts)
    tails = np.minimum(1, np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1])[:, list(d.AT)]
    ridge = np.asarray([direct(models, x) for x in xs], float).reshape(-1, len(d.AT))
    out = {"base": ridge, "process": tails, "half": (ridge + tails) / 2}
    for est in out.values():
        require(
            np.isfinite(est).all()
            and (est >= 0).all()
            and (est <= 1).all()
            and (np.diff(est, axis=1) <= 0).all(),
            "Count order violation",
        )
    require(
        (
            np.abs(tails[:, 0] - ma.predict(ma.compile_kernel(prior), counts)) < 1e-11
        ).all(),
        "P(N>0) differs from original probability",
    )
    return out


def hits(seqs):
    return np.array(
        [sum(j == 0 and a.BUY <= age < a.END for age, j in seq) for seq in seqs], int
    )


def freeze():
    conf = read(d.PLAN, PLAN)
    tapes, samples = base.load()
    obs = tapes["recent"]
    train = samples["recent"]
    require(
        len(train) == len(obs) == 847 and all(r["day"] < "2026-12-28" for r in train),
        "Training range",
    )
    x = np.asarray([r["x"] for r in train])
    actual = hits(obs)
    require(
        np.array_equal(actual > 0, [r["flow"][0] for r in train]),
        "Observed demand mismatch",
    )
    models = [m.fit_ridge(x, (actual >= v).astype(float)) for v in d.AT]
    est = predict(models, x.tolist(), [arrivals_audit.prefix_only(seq) for seq in obs])
    thresholds = {
        k: np.quantile(v, 0.90, axis=0, method="higher").tolist()
        for k, v in est.items()
    }
    when = read(d.MODEL)["time_ns"] if d.MODEL.exists() else time.time_ns()
    require(conf["time_ns"] <= when < conf["future"]["start"] * 10**9, "Freeze missed")
    return {
        "time_ns": when,
        "plan": PLAN,
        "code": digest(__file__),
        "sample": base.COUNTS,
        "process": arrivals_audit.PIN,
        "max_count": int(actual.max()),
        "targets": d.AT,
        "direct": models,
        "q90": thresholds,
        "promotion": False,
        "execution_allowed": False,
    }


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    with threadpool_limits(limits=1):
        output = freeze()
    print(
        check_write(d.MODEL, encode(output, pretty=True)),
        output["max_count"],
        [m["hits"] for m in output["direct"]],
    )
