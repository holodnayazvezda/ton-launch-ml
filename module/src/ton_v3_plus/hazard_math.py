"""Inputs and logistic-offset estimators for a fixed risk split experiment."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from tonml.core import require

from . import hazard_design as d
from . import partition, support_bound

COMMON = (
    "constant",
    "stake01",
    "stake05",
    "stake1",
    "stake2",
    "fee",
    "loss",
    "writeoff",
    "miss",
    "positive",
)
GEOMETRY = (
    "available",
    "depth",
    "log_reserve",
    "loss_floor",
    "risk_possible",
    "static",
    "flat_distance",
    "flat_loss",
    "all_distance",
    "sale_possible",
    "threshold_fraction",
    "entry_refused",
    "near_completion",
)


def mechanism(state, stake):
    if state is None:
        return [0.0] * len(GEOMETRY), True
    stats = support_bound.static_stress(state, stake)
    if stats is None:
        return [0.0] * len(GEOMETRY), True
    low = stats["lower_nt"]
    allowed = 5 * low <= -stake
    status = stats["status"]
    ordinary = status == "ordinary"
    level = stats.get("sale_fraction")
    # Scales fixed in advance. Missing threshold and a full sale are distinct.
    q = [
        1.0,
        state[5] / state[2],
        np.log1p(state[6] / 10**9) / 5,
        float(np.clip((low / stake + 0.20) * 5, -2, 2)),
        float(allowed),
        float(ordinary),
        float(np.clip((stats["flat_nt"] / stake + 0.20) * 20, -2, 2))
        if ordinary
        else 0.0,
        float(ordinary and 5 * stats["flat_nt"] <= -stake),
        float(np.clip((stats["exit_all_nt"] / stake + 0.20) * 5, -2, 2))
        if ordinary
        else 0.0,
        float(level is not None),
        0.0 if level is None else float(level),
        float(status == "static_entry_miss"),
        float(status == "near_completion"),
    ]
    return q, allowed


def design(g, states):
    """No observed label, outcome, creator or time used as a model feature."""
    n = len(states)
    require(n == len(g["id"]) and len(g["j"]) == n, "State alignment")
    risk, u, miss, profit = g["data"][:, 2, [12, 9, 10, 11]].T
    require(
        np.all(
            (u >= 0)
            & (u <= risk + 1e-10)
            & (risk <= 1 + 1e-10)
            & (risk + profit + miss <= 1 + 1e-9)
        ),
        "Cash summary is incoherent",
    )

    def lp(p):
        return logit(np.clip(p, d.CLIP, 1 - d.CLIP))

    cond = (risk - u) / np.maximum(1 - u, d.CLIP)
    offsets = np.column_stack((lp(risk), lp(u), lp(cond)))
    common = np.column_stack(
        (
            np.ones(n),
            np.eye(4)[g["j"].astype(int)],
            np.minimum(g["fee"] / 300, 2.0),
            lp(risk) / 3,
            lp(u) / 3,
            lp(miss) / 3,
            lp(profit) / 3,
        )
    )
    extra = np.empty((n, len(GEOMETRY)), float)
    possible = np.ones(n, bool)
    for i, (state, j) in enumerate(zip(states, g["j"], strict=True)):
        require(state is None or state[4] == g["fee"][i], "State fee")
        extra[i], possible[i] = mechanism(state, partition.SIZES[j])
    require(
        common.shape == (n, len(COMMON))
        and np.isfinite(extra).all()
        and np.isfinite(common).all(),
        "Input design",
    )
    return {
        "x": np.column_stack((common, extra)),
        "eligible": possible,
        "offset": offsets,
        "base": risk,
        "u": u,
    }


def logistic(x, prior, label, w):
    """Minimize sum w*Bernoulli loss + 0.5*lambda*||beta||^2, including intercept."""
    n, p = x.shape
    require(
        prior.shape == (n,)
        and label.shape == (n,)
        and w.shape == (n,)
        and np.all(w > 0)
        and np.isin(label, [0.0, 1.0]).all(),
        "Fit data",
    )
    eye = np.eye(p) * d.L2
    beta = np.zeros(p, float)
    if n == 0:
        return beta.tolist()

    def loss(b):
        h = prior + x @ b
        return float(w @ (np.logaddexp(0, h) - label * h) + 0.5 * d.L2 * (b @ b))

    for _ in range(60):
        prob = expit(prior + x @ beta)
        grad = x.T @ (w * (prob - label)) + d.L2 * beta
        if abs(grad).max() < 1e-8:
            break
        hessian = x.T @ ((w * prob * (1 - prob))[:, None] * x) + eye
        step = np.linalg.solve(hessian, grad)
        if float(grad @ step) < 1.0e-15:
            break
        start = loss(beta)
        for k in range(40):
            scale = 2.0 ** (-k)
            candidate = beta - scale * step
            if loss(candidate) <= start - 1.0e-4 * scale * (grad @ step) + 1.0e-11:
                beta = candidate
                break
        else:
            raise ValueError("Loss did not decrease")
    grad = x.T @ (w * (expit(prior + x @ beta) - label)) + d.L2 * beta
    require(
        np.max(np.abs(grad)) < 3.0e-6 and np.isfinite(beta).all(),
        "Gradient convergence",
    )
    return beta.tolist()


def mature(t, cut):
    return t + 1025 <= cut


def fit(g, feats, cut):
    ix = np.flatnonzero(mature(g["t"], cut))
    if not len(ix):
        return None
    ids, group, counts = np.unique(g["id"][ix], return_inverse=True, return_counts=True)
    require(
        counts.max() <= 4 and len(ix) == np.isin(g["id"], ids).sum(),
        "Partial launch history",
    )
    w = 1 / counts[group]
    y = g["truth"][ix, 5]
    u = g["truth"][ix, 2]
    require(np.all(u <= y), "Unobserved loss convention")
    x = feats["x"][ix]
    z = feats["offset"][ix]
    sel = (u == 0) & feats["eligible"][ix]
    return {
        "latest_label": int(np.max(g["t"][ix])) + 1025,
        "n": len(ids),
        "rows": len(ix),
        "logistic": logistic(x[:, : len(COMMON)], z[:, 0], y, w),
        "geometry": logistic(x, z[:, 0], y, w),
        "writeoff": logistic(x, z[:, 1], u, w),
        "known": logistic(x[sel], z[sel, 2], y[sel], w[sel]),
    }


def predict(feats, model, ix):
    p = feats["base"][ix]
    if model is None:
        return np.column_stack((*(p for _ in d.RULE), feats["u"][ix]))
    x = feats["x"][ix]
    z = feats["offset"][ix]
    b = expit(z[:, 0] + x[:, : len(COMMON)] @ model["logistic"])
    direct = expit(z[:, 0] + x @ model["geometry"])
    u = expit(z[:, 1] + x @ model["writeoff"])
    conditional = expit(z[:, 2] + x @ model["known"]) * feats["eligible"][ix]
    split = u + (1 - u) * conditional
    out = np.column_stack((p, b, direct, split, 0.5 * (split + p), u))
    require(
        np.isfinite(out).all() and np.all(out >= 0) and np.all(out <= 1 + 1e-10),
        "Probability range",
    )
    return out
