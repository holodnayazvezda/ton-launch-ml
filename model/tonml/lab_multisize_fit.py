"""One fixed ridge objective for separate or shared slopes with stake offsets."""

from __future__ import annotations

import math

from . import trigger_net as model
from .core import require

C = 0.1
PSEUDO = 0.5


def objective(theta, xs, labels, weight, group):
    import numpy as np
    from scipy.special import expit

    dimensions = xs.shape[1]
    beta, intercept = theta[:dimensions], theta[dimensions:]
    z = xs @ beta + intercept[group]
    # logaddexp avoids subtracting two large values on a positive label.
    loss = float(weight @ np.logaddexp(0.0, np.where(labels, -z, z))) + float(beta @ beta) / (2 * C)
    error = weight * (expit(z) - labels)
    return loss, np.r_[
        xs.T @ error + beta / C, np.bincount(group, weights=error, minlength=len(intercept))
    ]


def optimize(normalized, groups, weight):
    import numpy as np
    from scipy.optimize import minimize

    index = []
    labels = []
    weights = []
    membership = []
    prior = []
    zero = len(normalized)
    for j, points in enumerate(groups):
        require(points, "No scoreable training opportunities at this stake")
        x_idx, y_values = zip(*points, strict=True)
        index.extend([*x_idx, zero, zero])
        labels.extend([*y_values, 0, 1])
        weights.extend([weight] * len(points) + [PSEUDO * weight] * 2)
        membership.extend([j] * (len(points) + 2))
        positives = sum(y_values)
        prior.append(math.log((positives + PSEUDO) / (len(points) - positives + PSEUDO)))
    x = np.concatenate((normalized, np.zeros((1, normalized.shape[1]))), axis=0)[np.array(index)]
    init = np.r_[np.zeros(x.shape[1]), prior]
    fitted = minimize(
        objective,
        init,
        (x, np.asarray(labels), np.asarray(weights), np.asarray(membership)),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=1000, ftol=1e-14, gtol=1e-7),
    )
    gradient = float(np.abs(fitted.jac).max())
    require(
        fitted.success and np.isfinite(fitted.x).all() and gradient < 0.01,
        f"Shared slope optimization did not converge ({fitted.message}, gradient {gradient})",
    )
    return dict(
        beta=fitted.x[: x.shape[1]].tolist(),
        intercept=fitted.x[x.shape[1] :].tolist(),
        iterations=int(fitted.nit),
        gradient=gradient,
        objective=float(fitted.fun),
    )


def fit(train, meta, panel, n_stakes):
    import numpy as np

    x = np.array([normalize(row, meta) for row in train])
    cases = [[] for _ in range(n_stakes)]
    for i, row in enumerate(train):
        for stake, target in enumerate(panel[row["key"]]):
            if target.scoreable:
                cases[stake].append((i, target.y))
    return dict(
        separate=[optimize(x, [points], 1.0) for points in cases],
        shared=optimize(x, cases, 1 / n_stakes),
        scoreable_n=[len(points) for points in cases],
        positives=[sum(y for _, y in points) for points in cases],
    )


def normalize(row, meta):
    return model.v.r.normalize(row["inputs"], meta["center"], meta["scale"])


def one_score(head, x, stake):
    score = math.fsum(a * b for a, b in zip(head["beta"], x, strict=True)) + head["intercept"][stake]
    return model.sigmoid(score)


def forecast(x, fitted, items):
    return tuple(
        (one_score(fitted["separate"][j], x, 0), one_score(fitted["shared"], x, j))
        if target.scoreable
        else (0.0, 0.0)
        for j, target in enumerate(items)
    )
