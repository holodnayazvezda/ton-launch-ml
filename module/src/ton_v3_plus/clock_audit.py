"""One fixed future trade, same 606 launches, two information sets.

Offline only. Age-80 eligibility is held fixed across arms. A short-prefix
benchmark therefore does not represent a deployable age-15 trading rule.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import clock_features, grid, grid_replay, partition, reliability
from .sources import HOME, check_write

ROOT = HOME / "clock80"
PLAN = "5b64db13adb33b30680d51a654b91a52dd3104bb5e3e6c3c329a373049f3eb66"
MATRIX = "a68f41e0bb0f5a08a09bd08a01069a7fdc1e36fccf645c8b0b447ce498a53d40"
ARMS = ("first15", "grid80", "address80")


def inputs():
    file = ROOT / "matched.json.gz"
    require(digest(file) == MATRIX and digest(ROOT / "PLAN.md") == PLAN, "Wrong survey")
    d = json.loads(gzip.decompress(file.read_bytes()))
    require(
        d["inputs"] == digest(clock_features.__file__)
        and d["source"] == grid_replay.DATA
        and d["plan"] == PLAN
        and not (d["training_on_test"] or d["execution_allowed"]),
        "Clock source mismatch",
    )
    rows = {}
    for group, data in zip(("train", "test"), grid_replay.inputs(), strict=True):
        stacks = {k: [] for k in ARMS}
        y = []
        meta = []
        for (x, labels), (early, flow, issuer, day, n, m) in zip(
            data, d[group], strict=True
        ):
            require(
                len(early) == len(x) == 8
                and len(flow) == 4
                and all(math.isfinite(v) for v in x + early + flow)
                and early[-1] == x[-1]
                and 0 <= n <= m
                and (n < m or not any(flow)),
                "Shape or clock violation",
            )
            stacks["first15"].append(early)
            stacks["grid80"].append(x)
            stacks["address80"].append([*x, *flow])
            meta.append((issuer, day, n, m))
            y.append([pair[0] for pair in labels])
        labels = np.array(y, dtype=float)
        require(
            labels.shape == (len(data), 4, 6) and np.isin(labels, (0, 1)).all(),
            "Target shape",
        )
        rows[group] = (stacks, labels, meta)
    require(
        max(m[1] for m in rows["train"][2]) < min(m[1] for m in rows["test"][2]),
        "Training time",
    )
    return rows


def fit(xs, labels):
    x = np.asarray(xs, dtype=float)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd < 1e-10] = 1
    z = np.clip((x - mu) / sd, -5, 5)
    coefs = []
    max_gradient = 0.0
    for y in labels.reshape(len(x), -1).T:

        def objective(b, y=y):
            logit = b[0] + z @ b[1:]
            diff = expit(logit) - y
            value = (np.logaddexp(0.0, logit) - logit * y).sum() + 5.0 * (b[1:] @ b[1:])
            return value, np.r_[diff.sum(), z.T @ diff + 10.0 * b[1:]]

        opt = minimize(
            objective, np.zeros(1 + x.shape[1]), method="BFGS", jac=True, tol=1e-8
        )
        gradient = float(np.max(np.abs(opt.jac)))
        require(gradient < 1e-5 and np.isfinite(opt.x).all(), "Non-convergence")
        coefs.append(opt.x)
        max_gradient = max(max_gradient, gradient)
    return mu, sd, np.array(coefs), max_gradient


def predict(params, xs):
    mu, sd, coef, _ = params
    z = np.clip((np.asarray(xs) - mu) / sd, -5, 5)
    direct = expit(z @ coef[:, 1:].T + coef[:, 0]).reshape(len(xs), 4, 6)
    out = np.empty_like(direct)
    for i, launch in enumerate(direct):
        for j, q in enumerate(launch):
            clean = partition.project(
                dict(zip(partition.FIELDS, map(float, q), strict=True))
            )
            out[i, j] = [clean[k] for k in partition.FIELDS]
    require(
        np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1,
        "Invalid probability",
    )
    return out


def describe(p, y):
    err = (p - y) ** 2
    table = {}
    for j, k in enumerate(partition.SIZES):
        prob = p[:, j, 0]
        events = y[:, j, 0]
        table[str(k)] = {
            "hits": int(events.sum()),
            "frequency": float(events.mean()),
            "mean": float(prob.mean()),
            "brier": float(err[:, j, 0].mean()),
            "ap": reliability.ap(
                [(float(a), bool(b)) for a, b in zip(prob, events, strict=True)]
            ),
            "all_targets": float(err[:, j].mean()),
        }
    return {"by_nanoton": table, "brier_all": float(err.mean())}


def interval(v, cluster):
    # Reweight launches in groups sharing the same issuer, never separate stakes.
    rng = np.random.default_rng(27)
    _, c = np.unique(cluster, return_inverse=True)
    n = np.bincount(c)
    totals = np.bincount(c, weights=v)
    draws = []
    for _ in range(50):
        resample = rng.integers(len(n), size=(100, len(n)))
        draws.extend(totals[resample].sum(axis=1) / n[resample].sum(axis=1))
    return np.quantile(draws, [0.025, 0.975]).tolist()


def paired(p, ref, y, meta):
    cluster, day, n, m = map(np.asarray, zip(*meta, strict=True))
    err = (p - y) ** 2
    base = (ref - y) ** 2
    delta = err - base
    out = {}
    for j, k in enumerate(partition.SIZES):
        v = delta[:, j, 0]
        hits = y[:, j, 0].astype(bool)
        drop = (v.sum() - v[hits]) / (len(v) - 1)
        out[str(k)] = {
            "delta": float(v.mean()),
            "relative": float(v.mean() / base[:, j, 0].mean()),
            "by_issuer_95": interval(v, cluster),
            "without_1_positive": [float(drop.min()), float(drop.max())]
            if len(drop)
            else None,
            "without_day": {
                str(t): float(v[day != t].mean()) for t in sorted(set(day))
            },
            "same_prefix_delta": float(v[n == m].mean()),
            "new_trades_delta": float(v[n != m].mean()),
            "max_abs_change": float(np.max(np.abs(p[:, j, 0] - ref[:, j, 0]))),
        }
    return {"by_nanoton": out, "all_marks_delta": float(delta.mean())}


def study():
    q = inputs()
    train, truth, meta = q["train"]
    test, y, slots = q["test"]
    fitted = {a: fit(train[a], truth) for a in ARMS}
    predictions = {a: predict(fitted[a], test[a]) for a in ARMS}
    control = grid.load()[0]
    old = np.array(
        [
            [
                [s[k] for k in partition.FIELDS]
                for s in partition.view(control, x).values()
            ]
            for x in test["grid80"]
        ]
    )
    gap = float(np.max(np.abs(old - predictions["grid80"])))
    require(gap < 1e-9 and old.shape == (606, 4, 6), "Changed base grid refit")
    predictions["grid80"] = old
    groups = {}
    for name in ARMS:
        groups[name] = describe(predictions[name], y)
    pairs = {}
    for cand in ("first15", "address80"):
        pairs[cand] = paired(predictions[cand], old, y, slots)
    slices = {}
    for name, predicate in (
        ("unchanged", lambda a, b: a == b),
        ("new_trades", lambda a, b: b > a),
    ):
        mask = np.array([predicate(a, b) for _, _, a, b in slots])
        slices[name] = {
            "n": int(mask.sum()),
            "arms": {k: describe(p[mask], y[mask]) for k, p in predictions.items()},
        }
    return {
        "plan": PLAN,
        "matrix": MATRIX,
        "parent": grid_replay.DATA,
        "training_on_test": False,
        "execution_allowed": False,
        "promotion": False,
        "historical_only": True,
        "n_train": len(meta),
        "n_test": len(slots),
        "train_first": min(t[1] for t in meta),
        "train_last": max(t[1] for t in meta),
        "test_days": sorted({v[1] for v in slots}),
        "issuers": len({v[0] for v in slots}),
        "additional_support": {
            key: np.count_nonzero(np.array(x["address80"])[:, 8:], axis=0).tolist()
            for key, x in (("train", train), ("test", test))
        },
        "refit_max_error": gap,
        "max_gradient": max(v[-1] for v in fitted.values()),
        "arms": groups,
        "vs_grid": pairs,
        "slices": slices,
        "note": "Same +80 eligibility and outcome at +245 in every arm. Exploratory. The early benchmark cannot establish the tradable population at +15.",
    }


def _match(a, b):
    if type(a) is float:
        require(
            type(b) is float and math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-8),
            "Numeric audit",
        )
    elif isinstance(a, dict):
        require(isinstance(b, dict) and set(a) == set(b), "Audit keys")
        for k in a:
            _match(a[k], b[k])
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), "Audit lengths")
        for v, w in zip(a, b, strict=True):
            _match(v, w)
    else:
        require(type(a) is type(b) and a == b, "Audit value")


def run(verify):
    with threadpool_limits(limits=1):
        output = study()
    path = ROOT / "report.json"
    if verify:
        _match(output, read(path))
    else:
        print(check_write(path, encode(output, pretty=True)))
    key = "1000000000"
    for name, group in output["arms"].items():
        row = group["by_nanoton"][key]
        print(name, row["brier"], row["ap"], group["brier_all"])
    for k, q in output["vs_grid"].items():
        print(k, q["by_nanoton"][key])


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("No network")

    sys.addaudithook(offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
