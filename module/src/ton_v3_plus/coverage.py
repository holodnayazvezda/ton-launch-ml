"""Experimental separate reliability model. It has no role in trade selection."""

from __future__ import annotations

import gzip
import io
import sys
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import metrics
from ton_v3 import dataset as ds
from ton_v3 import forest
from tonml.core import encode, read, require

from . import coverage_design, fit, matrix
from .coverage_design import ROOT

PIN = "8eea9758c51e31e5cb2d418aed9c589a01ab85078126bd43acb51b8c33a690b6"
BOUND = 1e-5


def score(z):
    x = matrix.project(z, "all")
    excluded = z.extra["claim"]
    y = z.status == 1
    risk = np.full(len(z.j), np.nan)
    freq = np.full_like(risk, np.nan)
    timeline = []
    from ton_v3.fit_final import export

    for cut, rows, test, take, back in ds.folds(z):
        train = rows[~excluded[rows]]
        model = estimator().fit(x[train], y[train].astype(float))
        panel = model.predict(x[test])
        risk[take] = panel[back, z.j[take]]
        freq[take] = ((y[train].sum(0) + 0.4) / (len(train) + 20))[z.j[take]]
        timeline.append([cut, int(z.ready[train].max()), len(train), len(test)])
        if len(timeline) % 30 == 0:
            print("coverage", len(timeline), flush=True)
    require(
        len(timeline) == 154
        and all(r[1] <= r[0] for r in timeline)
        and np.isfinite(risk).all()
        and np.isfinite(freq).all(),
        "Coverage fold failure",
    )
    tr = np.flatnonzero(z.complete & (z.ready <= c.END) & ~excluded)
    model = estimator().fit(x[tr], y[tr].astype(float))
    # A portable four-output representation also works with the common tree reader.
    splits = export(model, {"weights": [1.0], "center": False})
    pack = gzip.compress(encode(splits), mtime=0)
    stamp = c.once(ROOT / "forest.json.gz", pack)
    loaded = forest.load_gz(ROOT / "forest.json.gz", stamp)
    yhat = np.array([forest.predict_one(loaded, row)[:4] for row in x])
    require(abs(model.predict(x) - yhat).max() < 1e-12, "Reliability model parity")
    params = {
        "trees": stamp,
        "width": x.shape[1],
        "trained": len(tr),
        "maturity": int(z.ready[tr].max()),
        "frequency": ((y[tr].sum(0) + 0.4) / (len(tr) + 20)).tolist(),
        "cutoff": c.END,
        "created_ns": read(ROOT / "model.json")["created_ns"]
        if (ROOT / "model.json").exists()
        else time.time_ns(),
        "protocol": PIN,
        "execution_allowed": False,
        "trading_signal": False,
    }
    model_hash = c.once(ROOT / "model.json", encode(params, pretty=True))
    preds = {
        "forest": risk,
        "frequency": freq,
        "conditional": z.ds.v[:, 1],
        "half": (risk + freq) * 0.5,
    }
    return (
        {k: np.clip(v, BOUND, 1 - BOUND) for k, v in preds.items()},
        timeline,
        model_hash,
    )


def estimator():
    return ExtraTreesRegressor(
        n_estimators=48,
        min_samples_leaf=24,
        max_depth=10,
        max_features=28,
        n_jobs=1,
        random_state=31125,
    )


def summarize(z, v, obs, preds, group, *, interval=False):
    sample = group[z.ds.launch]
    available = group[v.idx]
    amount = z.j[sample]
    weight = fit.target_weight(z)[sample]
    target = obs[sample]

    def average(data):
        return float(np.average(data, weights=weight))

    def one(p):
        current = p[sample]
        aps = [
            metrics.average_precision(target[amount == j], current[amount == j])
            for j in range(4)
        ]
        finite_ap = [val for val in aps if val is not None]
        return {
            "predicted": average(current),
            "brier": average((target - current) ** 2),
            "logloss": average(metrics.cross_entropy(current, target)),
            "ap": float(np.mean(finite_ap)) if finite_ap else None,
            "calibration": metrics.calibration(
                current,
                target,
                [0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0],
            ),
        }

    result = {
        "n": int(available.sum()),
        "actual": average(target),
        "unknown_n": len(np.unique(z.ds.launch[sample & obs])),
        "profiles": int(sample.sum()),
        "scores": {name: one(q) for name, q in preds.items()},
    }
    if interval:
        diff = {}
        for name in ("frequency", "conditional"):
            change = v.by_launch(
                (preds["forest"] - obs) ** 2 - (preds[name] - obs) ** 2
            )[available]
            excluded = v.owner[available]
            ids = np.unique(excluded)
            total = np.bincount(excluded, weights=change)
            favorable = ids[np.argsort(total[ids], kind="stable")[:10]]
            trial = metrics.Audit(z.ds)
            trial.week = trial.week[available]
            trial.owner = trial.owner[available]
            diff[name] = {
                "delta": float(change.mean()),
                "ci95": trial.intervals(change),
                "drop10": float(change[~np.isin(excluded, favorable)].mean()),
            }
        result["comparisons"] = diff
    return result


def run():
    require(coverage_design.lock() == PIN, "Coverage design")
    z = matrix.load()
    obs = z.ds.status == 1
    v = metrics.Audit(z.ds)
    preds, log, stamp = score(z)
    whole = np.ones(v.N, dtype=bool)
    primary = whole.copy()
    primary[z.ds.launch[z.extra["claim"][z.lookup]]] = False
    dec = z.ds.moment >= fit.train.DEV_END
    fee = np.zeros(v.N, dtype=int)
    fee[z.ds.launch] = z.extra["fee"][z.lookup]
    subsets = {
        "all": whole,
        "primary": primary,
        "december": dec & primary,
        "fee_300": primary & (fee == 300),
        "fee_25": primary & (fee == 25),
        "pre_december": primary & ~dec,
    }
    buf = io.BytesIO()
    np.savez_compressed(buf, **preds)
    report = {
        "study": PIN,
        "model": stamp,
        "forecasts": c.once(ROOT / "oof.npz", buf.getvalue()),
        "groups": {
            k: summarize(z, v, obs, preds, mask, interval=k == "primary")
            for k, mask in subsets.items()
        },
        "timeline": log,
        "execution_allowed": False,
        "trading_signal": False,
        "shadow": True,
    }
    print(c.once(ROOT / "audit.json", encode(report, pretty=True)))
    for k, item in report["groups"].items():
        print(
            k,
            item["n"],
            item["unknown_n"],
            {x: round(y["brier"], 7) for x, y in item["scores"].items()},
        )
    print(report["groups"]["primary"]["comparisons"])


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    with threadpool_limits(limits=1):
        run()
