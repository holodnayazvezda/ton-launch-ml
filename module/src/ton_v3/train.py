"""Reproducible, CPU-only, chronological experiments on joint launch outcomes."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import metrics
from tonml.core import digest, encode, read, require, utc

from . import dataset as ds

DEV_END = utc("2026-12-01")
SEED = 31122026
JOINT = (2.0, 1.0, 1.5, 0.8, 1.0, 1.0)
ECON = (3.0, 1.0, 0.0, 0.5, 0.0, 0.0)


def spec(
    kind="et",
    view="intent",
    *,
    depth=13,
    leaf=16,
    count=72,
    features=24,
    weights=JOINT,
    seed=SEED,
    center=False,
):
    return {
        "kind": kind,
        "view": view,
        "depth": depth,
        "leaf": leaf,
        "count": count,
        "features": features,
        "weights": list(weights),
        "seed": seed,
        "center": center,
    }


SCREEN = {
    "et_base": spec(view="base"),
    "et_flow": spec(view="flow"),
    "et_intent": spec(),
    "et_fine": spec(depth=17, leaf=6, features=36),
    "et_economy": spec(depth=15, leaf=10, center=True, weights=ECON),
    "rf_intent": spec("rf", depth=14, leaf=10, count=48, features=18),
    "rf_flow": spec("rf", "flow", depth=14, leaf=10, count=48, features=18),
}


def fit(z, train, cfg):
    """Split only on past *complete* four-stake outcomes, one sample per token."""
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

    require(
        z.complete[train].all() and len(np.unique(train)) == len(train), "Partial token"
    )
    X = z.views[cfg["view"]][train]
    Y = z.Y[train].copy()
    if cfg["center"]:
        Y[:, 0] -= z.flat[train]
    weights = np.array(cfg["weights"])
    require(weights.shape == (6,) and (weights >= 0).all(), "Target weights")
    # Zero-weight outcomes are left out explicitly, including at serving time.
    Y = Y[:, weights > 0] * weights[weights > 0, None]
    kwargs = {
        "n_estimators": cfg["count"],
        "min_samples_leaf": cfg["leaf"],
        "max_depth": cfg["depth"],
        "max_features": cfg["features"],
        "n_jobs": 1,
        "random_state": cfg["seed"],
    }
    cls = {"et": ExtraTreesRegressor, "rf": RandomForestRegressor}[cfg["kind"]]
    return cls(**kwargs).fit(X, Y.reshape(len(X), -1))


def evaluate(model, z, test, cfg):
    weights = np.array(cfg["weights"])
    raw = model.predict(z.views[cfg["view"]][test])
    out = np.full((len(test), 6, 4), np.nan)
    out[:, weights > 0] = raw.reshape(len(test), -1, 4) / weights[weights > 0, None]
    if cfg["center"]:
        out[:, 0] += z.flat[test]
    return out


def walk(z, cfg, stride=1, *, screen=False, label="", trainer=fit, apply=evaluate):
    stamp = time.monotonic()
    result = np.full((6, len(z.j)), np.nan)
    covered = np.zeros(len(z.j), dtype=bool)
    log = []
    for step, (cut, train, test, take, back) in enumerate(ds.folds(z, stride)):
        if screen:
            # Never score December during exploratory model selection.
            sel = z.ready[test] - c.m.READY < DEV_END
            test = test[sel]
            take = take[sel[back]]
            if not len(test):
                continue
            back = np.searchsorted(test, z.lookup[take])
        require(
            not covered[take].any() and np.array_equal(test[back], z.lookup[take]),
            "Forecast index",
        )
        model = trainer(z, train, cfg)
        p = apply(model, z, test, cfg)
        result[:, take] = p[back, :, z.j[take]].T
        covered[take] = True
        log.append(
            [
                cut,
                int(z.ready[train].max()),
                len(train),
                len(test),
                len(take),
                hashlib.sha256(test.astype("<i8").tobytes()).hexdigest(),
            ]
        )
        if (step + 1) % 20 == 0:
            print(
                label,
                step + 1,
                "fits",
                int(covered.sum()),
                round(time.monotonic() - stamp, 1),
                flush=True,
            )
    expected = z.ds.moment[z.ds.launch] < (DEV_END if screen else c.END)
    require(
        np.array_equal(covered, expected)
        and np.isfinite(result[np.array(cfg["weights"]) > 0][:, covered]).all(),
        "Incomplete prediction matrix",
    )
    return result, log


def store(name, cfg, pred, history, *, directory="screen", stride=7):
    dst = ds.ROOT / directory / name
    buf = io.BytesIO()
    np.savez_compressed(buf, raw=pred)
    info = {
        "schema": "v3-rolling",
        "protocol": ds.PLAN,
        "cfg": cfg,
        "stride": stride,
        "folds": history,
        "matrix": digest(ds.ROOT / "tokens.json"),
        "output": c.once(dst / "pred.npz", buf.getvalue()),
        "execution_allowed": False,
    }
    return c.once(dst / "receipt.json", encode(info, pretty=True))


def load(name, directory="screen"):
    base = ds.ROOT / directory / name
    info = read(base / "receipt.json")
    require(
        info["protocol"] == ds.PLAN
        and info["matrix"] == digest(ds.ROOT / "tokens.json")
        and not info["execution_allowed"]
        and digest(base / "pred.npz") == info["output"]
        and all(row[1] <= row[0] for row in info["folds"]),
        "Changed model evidence",
    )
    with np.load(base / "pred.npz", allow_pickle=False) as f:
        return f["raw"], info


def row_stats(z, i, values, subset):
    y = z.target[i, subset]
    w = z.ds.weight[subset]
    j = z.j[subset]
    p = values[subset]
    require(len(p) and np.isfinite(p).all(), "Undefined prediction")
    if i != 0:
        p = np.clip(p, 1e-5, 1 - 1e-5)
    mse = np.average((p - y) ** 2, weights=w)
    if i == 0:
        return float(mse), None, None
    else:
        nll = np.average(metrics.cross_entropy(p, y), weights=w)
        ap = np.mean(
            [metrics.average_precision(y[j == a], p[j == a]) for a in range(4)]
        )
        return float(mse), float(nll), float(ap)


def compare(z, raw, name):
    dev = z.ds.moment[z.ds.launch] < DEV_END
    scores = {}
    for i, head in enumerate(ds.TARGETS[:4]):
        if np.isnan(raw[i]).all():
            continue
        rows = []
        for weight in (0.0, 0.25, 0.50, 0.75, 1.0):
            p = (1 - weight) * z.old[i] + weight * raw[i]
            mse, nll, ap = row_stats(z, i, p, dev)
            rows.append([weight, mse, nll, ap])
        scores[head] = rows
        print(
            name,
            head,
            "Brier/MSE NLL AP (weights 0,.25,.5,.75,1)",
            " ".join(
                "/".join(f"{n:.6f}" for n in entry[1:] if n is not None)
                for entry in rows
            ),
            flush=True,
        )
    return scores


def screen(arms):
    z = ds.load()
    for arm in arms:
        begin = time.monotonic()
        cfg = SCREEN[arm]
        dst = ds.ROOT / "screen" / arm
        if (dst / "receipt.json").is_file():
            pred, info = load(arm)
            require(info["cfg"] == cfg, "Changed experiment")
        else:
            pred, history = walk(z, cfg, 7, screen=True, label=arm)
            store(arm, cfg, pred, history)
        result = compare(z, pred, arm)
        c.once(dst / "exploration.json", encode(result, pretty=True))
        print(arm, round(time.monotonic() - begin, 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("arms", nargs="+", choices=list(SCREEN))
    args = parser.parse_args()
    sys.addaudithook(c.offline)
    with threadpool_limits(limits=1):
        screen(args.arms)
