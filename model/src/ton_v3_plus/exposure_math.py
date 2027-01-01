"""One fixed multinomial model and two ways to condition the old payment forecast."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from tonml.core import require

from . import distribution, partition, payoff, phase_math
from . import exposure_design as d


def matrix(x, mu, scale):
    z = (x - mu) / scale
    return np.column_stack((np.ones(len(x)), np.clip(z, -5, 5)))


def fit(x, y):
    x = np.asarray(x, float)
    labels = np.asarray(y, dtype=int)
    require(
        x.ndim == 2
        and len(x) == len(y)
        and np.isfinite(x).all()
        and set(labels.tolist()) == set(range(5)),
        "Training design",
    )
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-10] = 1.0
    z = matrix(x, center, scale)
    target = np.eye(5)[labels]

    def objective(vector):
        beta = vector.reshape(z.shape[1], 5)
        score = z @ beta
        logp = score - logsumexp(score, axis=1, keepdims=True)
        loss = -np.sum(logp * target) + 0.5 * d.L2 * np.sum(beta[1:] ** 2)
        grad = z.T @ (np.exp(logp) - target)
        grad[1:] += d.L2 * beta[1:]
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


def probs(model, x):
    data = np.asarray(x, float)
    require(
        data.shape == (len(data), len(model["mu"])) and np.isfinite(data).all(),
        "Input design",
    )
    return softmax(matrix(data, model["mu"], model["scale"]) @ model["coef"], axis=1)


def apply(bundle, frozen, fit, x, seq, state):
    require(len(x) == len(seq) == len(state), "Misaligned state")
    n = len(x)
    forest = bundle[0][0]
    groups = np.asarray(frozen["classes"], int)
    raw = phase_math.probability(frozen["operator"], seq)
    w = np.asarray([distribution.weights(forest, v) for v in x], float).reshape(
        n, len(groups)
    )
    baseline = np.asarray(x, float).reshape(n, 8)
    full = np.column_stack(
        (baseline, np.asarray(state, float).reshape(n, len(fit["features"])))
    )
    p = probs(fit["control"], baseline)
    pnew = probs(fit["inventory"], full)
    prior, w0, _ = phase_math.tilt(w, groups, p)
    _, w1, w2 = phase_math.tilt(w, groups, pnew)
    flow = np.stack((prior, raw, p, pnew, (prior + pnew) / 2), axis=1)
    q = [partition.view(bundle[1][0], v) for v in x]
    by_size = []

    def adjust(wt, j, k):
        rows = [
            payoff.tilted(forest, p, j, a[str(k)]) for p, a in zip(wt, q, strict=True)
        ]
        return np.asarray(rows, float).reshape(w.shape)

    for j, k in enumerate(partition.SIZES):
        old = adjust(w, j, k)
        both = adjust(w2, j, k)
        classes = np.asarray([s[j][1] for s in forest["states"]], int)
        target = (classes[:, None] >> np.arange(6)) & 1
        require(
            np.all(np.abs((old - both) @ target) < 1.0e-10),
            "Original economic bands changed",
        )
        by_size.append((w, w0, w1, w2, old, both))
    return flow, by_size
