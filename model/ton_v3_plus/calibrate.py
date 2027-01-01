"""Fit only to matured, previously recorded walk-forward errors."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from ton_v2 import corpus as c
from ton_v2 import economics
from ton_v3 import dataset as ds
from tonml.core import require

from . import adjust, fit

NAMES = ("offset", "context")


def offsets(v, y, w, *, shrink):
    """Quadratic return offset, and one penalized logistic intercept per marginal."""
    result = np.zeros(6)
    result[0] = np.clip(w @ (y[0] - v[0]) / (w.sum() + 10 * shrink), -0.05, 0.05)
    if w.sum():
        base = logit(v[1:])
        x = result[1:]
        for _ in range(10):
            q = expit(base + x[:, None])
            grad = (q - y[1:]) @ w + shrink * x
            hess = (q * (1 - q)) @ w + shrink
            x[:] = np.clip(x - grad / hess, -1.0, 1.0)
    return result.tolist()


def project(p, residual, indices, j):
    q = p[:, indices].copy()
    require(len(residual) == 6, "Coefficient count")
    q[0] = np.clip(q[0] + residual[0], -1 - economics.COST / ds.SIZES[j[indices]], 1.0)
    for i in range(1, len(q)):
        if residual[i]:
            q[i] = np.clip(expit(logit(q[i]) + residual[i]), 1e-5, 1 - 1e-5)
    return q


def walk(z, reference, *, through=c.END):
    fee = z.extra["fee"][z.lookup]
    labels = np.asarray(
        [
            adjust.group(f, j, r, g)
            for f, j, r, g in zip(fee, z.j, reference[0], reference[2], strict=True)
        ]
    )
    clusters = {k: np.flatnonzero(labels == k) for k in sorted(set(labels))}
    weight = fit.target_weight(z)
    output = {n: np.full_like(reference, np.nan) for n in NAMES}
    log = []
    d = z.ds
    test_end = d.moment[d.launch] < through
    for cut in [*np.unique(d.rowcut[test_end]), through]:
        cut = int(cut)
        train = d.ready <= cut
        test = (d.rowcut == cut) & test_end
        latest = int(d.ready[train].max(initial=0))
        require(latest <= cut and not (train & test).any(), "Target leakage")
        log.append([cut, latest, int(train.sum()), int(test.sum())])
        # Scalar offsets use all observed errors. Group-specific corrections
        # decay with a four-week half life and shrink back to the original V3.
        params = {
            "offset": offsets(
                reference[:, train], z.target[:, train], weight[train], shrink=12.0
            ),
            "context": {},
        }
        output["offset"][:, test] = project(reference, params["offset"], test, z.j)
        recent = weight * np.exp2(np.minimum(0, (d.ready - cut) / (28 * 86400)))
        for key, ix in clusters.items():
            prior = ix[train[ix]]
            prediction = ix[test[ix]]
            centers = offsets(
                reference[:, prior], z.target[:, prior], recent[prior], shrink=10.0
            )
            params["context"][str(key)] = centers
            output["context"][:, prediction] = project(
                reference, centers, prediction, z.j
            )
        for k in np.flatnonzero(test)[:4]:
            for n in NAMES:
                portable = adjust.correction(
                    params, n, reference[:, k], fee[k], z.j[k], ds.SIZES[z.j[k]]
                )
                require(
                    np.max(np.abs(portable - output[n][:, k])) < 1e-12,
                    "Calibration parity",
                )
    for value in output.values():
        require(
            np.isfinite(value[:, test_end]).all()
            and np.isnan(value[:, ~test_end]).all(),
            "Scope",
        )
    return output, params, log
