"""One weight per launch, applied to all its seconds and all four position sizes."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from tonml.core import require

from . import (
    arrivals_audit,
    arrivals_fit,
    demand_view,
    distribution,
    partition,
    payoff,
    second,
)
from . import arrivals_math as ma
from . import day_design as d
from . import exposure_math as em
from . import phase_math as f


def balance(days, cap=d.CAP):
    names, index, counts = np.unique(days, return_inverse=True, return_counts=True)
    require(len(names) > 0 and cap > 0, "No training dates")
    raw = np.minimum(1.0, cap / counts)
    w = raw[index]
    return w / w.mean(), {
        str(day): [int(n), float(scale * n)]
        for day, n, scale in zip(names, counts, raw, strict=True)
    }


def point_process(sequences, w):
    counts = ma.series(sequences, 245)
    x, y = arrivals_fit.design(counts)
    # Pass (w*x,w*y) to the original Poisson solver. This changes negative
    # likelihood by the additive constant -sum(w*y*log(w)), not its gradient.
    omega = np.tile(w, 165)
    require(omega.shape == (len(x),) and (omega > 0).all(), "Wrong seconds")
    xw = x * omega[:, None]
    coefficients = np.column_stack(
        [arrivals_fit.solve(xw, y[:, j] * omega)[0] for j in range(3)]
    )
    beta = coefficients[5:].reshape(3, 3, 3)
    return {
        "rate": (coefficients[:5] / 60).tolist(),
        "beta": beta.tolist(),
        "radius": float(abs(np.linalg.eigvals(beta.sum(1))).max()),
    }


def multinomial(x, y, w):
    x = np.asarray(x, float)
    labels = np.eye(5)[y]
    require(
        w.shape == (len(x),) and np.all(w > 0) and abs(w.mean() - 1) < 1.0e-10,
        "Bad launch weights",
    )
    # Standardize on the same roster. Change the likelihood and nothing else.
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1.0e-10] = 1.0
    z = em.matrix(x, center, scale)
    target = labels * w[:, None]

    def objective(vector):
        beta = vector.reshape(z.shape[1], 5)
        score = z @ beta
        logp = score - logsumexp(score, axis=1, keepdims=True)
        loss = -np.sum(logp * target) + 0.5 * em.d.L2 * np.sum(beta[1:] ** 2)
        grad = z.T @ ((np.exp(logp) - labels) * w[:, None])
        grad[1:] += em.d.L2 * beta[1:]
        return float(loss), grad.ravel()

    initial = np.zeros((z.shape[1], 5))
    initial[0] = np.log(target.mean(0))
    fit = minimize(
        objective,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1.0e-15, "gtol": 1.0e-9, "maxiter": 500, "maxls": 50},
    )
    require(
        fit.success and np.max(np.abs(fit.jac)) < 1.0e-4, "Multinomial fit convergence"
    )
    return {
        "mu": center.tolist(),
        "scale": scale.tolist(),
        "coef": fit.x.reshape(z.shape[1], 5).tolist(),
    }


def demands(process, x, seq):
    n = len(x)
    series = ma.series(seq, 80)
    baseline = arrivals_audit.weights()["params"]
    terms = demand_view.params()[0]
    ridge = np.array([second.probability(terms, r) for r in x])
    a = ma.predict(ma.compile_kernel(baseline), series)
    b = ma.predict(ma.compile_kernel(process), series)
    p = np.column_stack((ridge, a, b, 0.5 * (ridge + a), 0.5 * (ridge + b)))
    require(p.shape == (n, 5), "Demand shape")
    return p


def forecast(bundle, phase, exposure, fit, x, seq, features):
    n = len(seq)
    require(len(x) == len(features) == n, "Length mismatch")
    model = bundle[0][0]
    groups = np.asarray(phase["classes"], int)
    old = f.probability(phase["operator"], seq)
    new = f.probability(fit["operator"], seq)
    w = np.asarray([distribution.weights(model, r) for r in x], float).reshape(
        n, len(groups)
    )
    day = w * np.asarray(fit["w"])
    day = day / day.sum(1, keepdims=True)
    prior = w @ np.eye(5)[groups]
    balanced = day @ np.eye(5)[groups]
    short = np.asarray(x, float).reshape(n, 8)
    full = np.column_stack(
        (short, np.asarray(features, float).reshape(n, len(exposure["features"])))
    )
    a = em.probs(exposure["control"], short)
    b = em.probs(fit["control"], short)
    c = em.probs(exposure["inventory"], full)
    z = em.probs(fit["inventory"], full)
    joint = (balanced + b + new) / 3
    flow = np.stack((prior, balanced, old, new, a, b, c, z, joint), axis=1)
    _, _, process_blend = f.tilt(day, groups, new)
    _, mix, _ = f.tilt(day, groups, joint)
    q = [partition.view(bundle[1][0], v) for v in x]
    by_size = []

    def adjust(wt, j, k):
        rows = [
            payoff.tilted(model, p, j, a[str(k)]) for p, a in zip(wt, q, strict=True)
        ]
        return np.asarray(rows, float).reshape(w.shape)

    for j, k in enumerate(partition.SIZES):
        base = adjust(w, j, k)
        changed = adjust(day, j, k)
        by_size.append((w, day, base, changed, process_blend, mix))
    return flow, by_size, demands(fit["process"], x, seq)
