"""Small deterministic Newton trees. Each bin and split sees training data up to one fold only."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import expit

from tonml.core import require

from . import heads
from .market import NAMES

TOTAL = len(NAMES)


def offsets(p):
    require(np.all((p > 0) & (p < 1)), "Bad offsets")
    return np.log(p) - np.log1p(-p)


def bound(cfg, binary):
    return math.log(cfg["odds_cap"]) if binary else float(cfg["roi_clip"])


def ridge(x, prior, truth, weight, binary, cfg):
    """A conservative baseline, with independent launch weights split among open profiles."""
    lam = cfg["linear_binary" if binary else "linear_real"]
    penalty = np.full(x.shape[1], float(lam))
    penalty[0] *= 0.3
    w = np.zeros(x.shape[1])
    z = offsets(prior) if binary else prior
    for _ in range(32):
        u = z + x @ w
        p = expit(u) if binary else u
        g = x.T @ (weight * (p - truth)) + penalty * w
        if np.abs(g).max() < 1e-7:
            break
        h = weight * p * (1 - p) if binary else weight
        H = x.T @ (x * h[:, None]) + np.diag(penalty)
        step = np.linalg.solve(H, g)
        w -= step / max(1.0, np.max(abs(x @ step)) / 2)
    else:
        raise ValueError("No convergence")
    require(np.isfinite(w).all(), "Invalid fit")
    return {"kind": "ridge", "w": w.tolist(), "limit": bound(cfg, binary)}


class Bins:
    def __init__(self, x, cfg):
        n, d = x.shape
        bins = cfg["bins"]
        rng = np.random.default_rng(cfg["seed"])
        sample = x if n <= 2048 else x[np.sort(rng.choice(n, size=2048, replace=False))]
        self.step = cfg["step"]
        self.seed = cfg["seed"]
        self.count = bins
        self.values = np.empty((n, d), dtype=np.uint8, order="F")
        self.edges = []
        eligible = []
        require(2 <= bins <= 255 and np.isfinite(sample).all(), "Threshold support")
        for j in range(d):
            values = sample[:, j]
            unique = np.unique(values)
            if len(unique) > bins:
                thresholds = np.sort(values)[
                    np.linspace(0, len(values) - 1, bins)[:-1].astype(int)
                ]
                edges = np.unique(thresholds[thresholds < unique[-1]])
            else:
                edges = unique[:-1]
            self.edges.append(edges)
            self.values[:, j] = np.searchsorted(edges, x[:, j], side="left")
            if len(edges):
                eligible.append(j)
        self.use = np.array(eligible)


def leaf_update(grad, hess, penalty, step, binary):
    adj = grad / (hess + penalty)
    if binary:
        adj = max(-2.0, min(2.0, adj))
    return float(step * adj)


def build_tree(bins, columns, gradient, hessian, w, cfg, binary):
    """Search depth-two axis-aligned splits. Histogram sums are local to a node."""
    m = bins.count
    raw = bins.values[:, columns]
    offset = np.arange(len(columns), dtype=np.int32) * m
    index = raw + offset
    width = int(m * len(columns))
    min_mass = cfg["min_mass"]
    depth = cfg["depth"]
    penalty = cfg["l2_binary" if binary else "l2_real"]
    delta = np.zeros(len(w), float)

    def step(rows, level):
        grad = gradient[rows]
        hess = hessian[rows]
        g, h = grad.sum(), hess.sum()
        val = leaf_update(g, h, penalty, cfg["step"], binary)
        if level and len(rows) > 2 * min_mass:
            mass = w[rows]
            total = mass.sum()
            if total >= 2 * min_mass:
                ix = index[rows].ravel()

                def prefix(values):
                    flat = np.repeat(values, len(columns))
                    sums = np.bincount(ix, weights=flat, minlength=width).reshape(-1, m)
                    return np.cumsum(sums[:, :-1], axis=1)

                left_mass = prefix(mass)
                ok = (left_mass >= min_mass) & (left_mass <= total - min_mass)
                if ok.any():
                    gl = prefix(grad)
                    hl = prefix(hess)
                    score = (
                        gl * gl / (hl + penalty)
                        + (g - gl) ** 2 / (h - hl + penalty)
                        - g * g / (h + penalty)
                    )
                    score[~ok] = -np.inf
                    col, cut = divmod(int(score.argmax()), m - 1)
                    if score[col, cut] > 1e-10:
                        j = int(columns[col])
                        if cut < len(bins.edges[j]):
                            edge = float(bins.edges[j][cut])
                            go = raw[rows, col] <= cut
                            require(go.any() and not go.all(), "Empty child")
                            return [
                                j,
                                edge,
                                step(rows[go], level - 1),
                                step(rows[~go], level - 1),
                            ]
        delta[rows] = val
        return val

    node = step(np.arange(len(w)), depth)
    return node, delta


def forest(x, prior, truth, weight, binary, cfg, *, width=TOTAL, cache=None):
    require(
        len(x) == len(truth) == len(weight) == len(prior) > 0 and (weight > 0).all(),
        "Training dimensions",
    )
    bins = Bins(x, cfg) if cache is None else cache
    eligible = bins.use[bins.use < width]
    require(len(eligible) > 0, "All features constant")
    rng = np.random.default_rng(cfg["seed"])
    z = offsets(prior) if binary else prior.copy()
    trees = []
    for _ in range(cfg["n_trees"]):
        estimate = expit(z) if binary else z
        g = weight * (truth - estimate)
        h = weight * estimate * (1 - estimate) if binary else weight
        subset = rng.choice(
            eligible, size=min(len(eligible), cfg["columns"]), replace=False
        )
        node, step = build_tree(bins, subset, g, h, weight, cfg, binary)
        z += step
        trees.append(node)
    return {"kind": "forest", "trees": trees, "limit": bound(cfg, binary)}


def apply(x, model):
    """Batched replay of the serialized predictor. No training data or labels are required."""
    if model["kind"] == "prior":
        return np.zeros(len(x))
    if model["kind"] == "ridge":
        result = x @ model["w"]
    else:
        require(model["kind"] == "forest", "Bad model")
        result = np.zeros(len(x))

        def walk(node, rows):
            if not isinstance(node, list):
                result[rows] += node
                return
            col, edge, left, right = node
            m = x[rows, col] <= edge
            walk(left, rows[m])
            walk(right, rows[~m])

        rows = np.arange(len(x))
        for node in model["trees"]:
            walk(node, rows)
    limit = model["limit"]
    answer = np.clip(result, -limit, limit)
    for i in sorted({0, len(x) // 2, len(x) - 1}):
        if len(x):
            require(
                abs(float(answer[i]) - heads.delta(model, x[i])) < 1e-11,
                "Serialization mismatch",
            )
    return answer
