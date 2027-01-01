"""Portable verification of the released 80-second diagnostics.

No raw blockchain records, identities, validation labels or simulations are
needed to fit the 24 direct logistic models and 3 ordinary 1 TON baselines.
The 606 later labels are used only for checking the frozen probabilities.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import sys
from hashlib import sha256

from tonml.core import encode, require

from . import grid, partition, second, second_view

DATA = "a770ff5c5f6554c73dceab537dca0f1a32c221f0b9035b77f68e0278089a94b8"
ORDINARY = {"positive": 0, "gain20": 1, "loss20": 2}


def inputs():
    raw = (grid.ROOT / "derived.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == DATA, "Changed inputs")
    d = json.loads(gzip.decompress(raw))
    require(
        tuple(d["stakes"]) == partition.SIZES
        and tuple(d["fields"]) == partition.FIELDS
        and d["clock"] == [80, 85, 245]
        and d["modes"] == ["pre_entry", "ordinary"]
        and len(d["train"]) == 847
        and len(d["check"]) == 606,
        "Shape",
    )
    return d["train"], d["check"]


def refit(train, current, one):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    from threadpoolctl import threadpool_limits

    revised = copy.deepcopy(current)
    simple = copy.deepcopy(one)
    with threadpool_limits(limits=1):
        x = np.asarray([u for u, _ in train], float)
        outcomes = np.asarray([y for _, y in train], float)
        require(
            x.shape == (847, 8) and outcomes.shape == (847, 4, 2, 6), "Training matrix"
        )
        mu, sd = x.mean(axis=0), x.std(axis=0)
        sd[sd < 1e-10] = 1
        z = np.clip((x - mu) / sd, -5, 5)

        def fit_one(labels):
            y = labels.copy()

            def objective(theta):
                odds = theta[0] + z @ theta[1:]
                grad = expit(odds) - y
                value = float(
                    (np.logaddexp(0.0, odds) - odds * y).sum()
                    + 5.0 * (theta[1:] @ theta[1:])
                )
                return value, np.r_[grad.sum(), z.T @ grad + 10.0 * theta[1:]]

            optimum = minimize(
                objective, np.zeros(9), method="BFGS", jac=True, tol=1e-8
            )
            require(np.abs(optimum.jac).max() < 1e-5, "Nonconvergence")
            return {
                "logistic": {
                    "coef": optimum.x.tolist(),
                    "mean": mu.tolist(),
                    "std": sd.tolist(),
                },
                "constant": float((y.sum() + 0.5) / (len(y) + 1)),
            }

        for j, size in enumerate(partition.SIZES):
            for i, k in enumerate(partition.FIELDS):
                revised["controls"][str(size)][k] = fit_one(outcomes[:, j, 0, i])
        for k, i in ORDINARY.items():
            simple[k] = fit_one(outcomes[:, 2, 1, i])
    return revised, simple


def check(*, train_again=False):
    base, _ = grid.load()
    one = second.weights()["models"]["245"]
    train, test = inputs()
    revised, simple = refit(train, base, one) if train_again else (base, one)
    n = 0
    worst = 0.0
    totals = {k: [] for k in partition.FIELDS}
    size_hits = {str(size): [0] * 6 for size in partition.SIZES}
    single = {k: [] for k in ORDINARY}
    for x, y in test:
        a = partition.view(base, x)
        b = partition.view(revised, x)
        for j, amount in enumerate(partition.SIZES):
            key = str(amount)
            for i, field in enumerate(partition.FIELDS):
                actual = y[j][0][i]
                require(actual in (0, 1), "Invalid holdout target")
                worst = max(worst, abs(a[key][field] - b[key][field]))
                totals[field].append((actual - b[key][field]) ** 2)
                size_hits[key][i] += actual
                n += 1
        for field, i in ORDINARY.items():
            ordinary = second.probability(one[field], x)
            other = second.probability(simple[field], x)
            single[field].append((other - y[2][1][i]) ** 2)
            worst = max(worst, abs(ordinary - other))
            n += 1
    results = grid.summary()
    expected = results["modes"]["pre_entry"]["losses"]
    original = second_view.summary()["results"]["clocks"]["245"]["metrics"]
    loss = {k: math.fsum(v) / len(v) for k, v in totals.items()}
    for k, v in loss.items():
        require(abs(expected[k]["projected"] - v) < 1e-9, "Grid score")
    for k, v in single.items():
        require(
            abs(original[k]["all"]["ridge"]["brier"] - math.fsum(v) / len(v)) < 1e-9,
            "Ordinary score",
        )
    for size, vec in size_hits.items():
        stats = results["by_size"][size]["observed"]
        require(vec == [stats[k] for k in partition.FIELDS], "Outcome count")
    require(worst <= 1e-7 and n == 16362, "Probability mismatch")
    return {
        "ok": True,
        "train_rows": len(train),
        "test_rows": len(test),
        "refit_models": 27 if train_again else 0,
        "probabilities": n,
        "max_abs_error": worst,
        "brier": loss,
        "execution_allowed": False,
    }


def offline(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Offline only")


if __name__ == "__main__":
    sys.addaudithook(offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", action="store_true")
    print(encode(check(train_again=parser.parse_args().refit)).decode().strip())
