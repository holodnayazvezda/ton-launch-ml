"""Single prespecified auxiliary experiment. No access to new holdout outcomes."""

from __future__ import annotations

import sys
import time

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import metrics
from tonml.core import digest, encode, read, require

from . import dataset as ds
from . import evaluate, net, pins, runtime, train


def fit(x, offset, y, weight):
    """Weighted offset logistic likelihood plus diagonal quadratic penalty."""
    penalty = np.full(x.shape[1], 4.0)
    penalty[0] = 1.0
    b = np.zeros(x.shape[1])

    def obj(value):
        t = offset + x @ value
        return float(
            weight @ np.logaddexp(0.0, np.where(y, -t, t))
            + 0.5 * (penalty * value) @ value
        )

    for _ in range(60):
        prob = expit(offset + x @ b)
        g = x.T @ (weight * (prob - y)) + penalty * b
        if abs(g).max() < 2e-7:
            break
        H = x.T @ ((weight * prob * (1 - prob))[:, None] * x) + np.diag(penalty)
        delta = np.linalg.solve(H, g)
        step = 1.0
        old = obj(b)
        while obj(b - delta * step) > old - 1e-4 * step * (g @ delta) + 1e-11:
            step *= 0.5
            require(step > 1e-8, "Line search failed")
        b -= step * delta
    require(np.max(np.abs(g)) < 1e-6 and np.isfinite(b).all(), "Nonconvergent fit")
    return b


def load():
    plan = read(net.ROOT / "plan.json", net.PLAN)
    config, stamp = runtime.load_config()
    require(
        plan["parent"] == stamp == pins.BUNDLE and not plan["execution_allowed"],
        "Incorrect parent",
    )
    report = read(ds.ROOT / "audit/development.json", config["audit"])
    z = ds.load()
    d = z.ds
    pred = []
    for arm, pin in report["fold_evidence"].items():
        require(
            digest(ds.ROOT / "full" / arm / "receipt.json") == pin,
            "Changed forest evidence",
        )
        pred.append(train.load(arm, "full")[0])
    require(len(pred) == 2 and len(np.unique(d.rowcut)) == 154, "Incomplete panel")
    trees = (pred[0] + pred[1]) * 0.5
    x = []
    offsets = []
    for i in range(len(d.y)):
        of, base = net.design(
            int(ds.SIZES[d.stake[i]]), d.v[i], z.old[0, i], z.old[1, i], trees[:, i]
        )
        x.append(base)
        offsets.append(of)
    y = d.pnl > 0
    require(np.array_equal(z.target[4], y), "Net label mismatch")
    return z, np.asarray(x), np.asarray(offsets), y


def walk(z, x, of, y):
    """Predict all four profiles with the same rolling cut and no same-launch target."""
    d = z.ds
    pred = {
        "nominal": expit(of),
        "constant": np.full(len(y), np.nan),
        "control": np.full(len(y), np.nan),
        "candidate": np.full(len(y), np.nan),
    }
    variants = {"control": x[:, :13], "candidate": x}
    folds = []
    scalar_error = 0.0
    for stamp in np.unique(d.rowcut):
        fit_idx = d.ready <= stamp
        idx = d.rowcut == stamp
        n = round(d.weight[fit_idx].sum())
        last = int(d.ready[fit_idx].max(initial=0))
        require(
            last <= stamp < d.ready[idx].min()
            and not (idx & fit_idx).any()
            and n == len(np.unique(d.launch[fit_idx])),
            "Outcome leakage",
        )
        folds.append([int(stamp), last, n, int(idx.sum())])
        for j in range(4):
            which = d.stake == j
            known = fit_idx & which
            pred["constant"][idx & which] = (1 + y[known].sum()) / (2 + known.sum())
        for name, xx in variants.items():
            b = (
                fit(xx[fit_idx], of[fit_idx], y[fit_idx], d.weight[fit_idx])
                if n >= 500
                else np.zeros(xx.shape[1])
            )
            p = np.clip(expit(of[idx] + xx[idx] @ b), net.EPS, 1 - net.EPS)
            output = np.array(
                [net.estimate(b, a, r) for a, r in zip(of[idx], xx[idx], strict=True)]
            )
            scalar_error = max(scalar_error, float(np.max(abs(p - output))))
            pred[name][idx] = p
    require(
        all(np.isfinite(v).all() for v in pred.values()) and scalar_error <= 1e-10,
        "Scoring drift",
    )
    final = {name: fit(xx, of, y, d.weight).tolist() for name, xx in variants.items()}
    return pred, final, folds, scalar_error


def score(z, y, pred):
    d = z.ds
    audit = metrics.Audit(d)
    picked, _, _ = evaluate.choices(z, audit, *z.old[:2])
    dec = d.moment[d.launch] >= train.DEV_END
    rows = {}
    for key, p in pred.items():
        by_size = {}
        for i, k in enumerate(ds.SIZES):
            m = d.stake == i
            by_size[str(k)] = {
                "n": int(m.sum()),
                "actual": float(y[m].mean()),
                "estimate": float(p[m].mean()),
                "brier": float(((y[m] - p[m]) ** 2).mean()),
                "ap": metrics.average_precision(y[m], p[m]),
            }
        data = {}
        for part, idx in (
            ("all", np.arange(len(p))),
            ("december", np.flatnonzero(dec)),
            ("v2_selected", picked),
            ("v2_selected_december", picked[dec[picked]]),
        ):
            w = None if part.startswith("v2_selected") else d.weight[idx]
            data[part] = {
                "n": len(idx),
                "n_launches": len(np.unique(d.launch[idx])),
                "hits": int(y[idx].sum()),
                "predicted": float(np.average(p[idx], weights=w)),
                "observed": float(np.average(y[idx], weights=w)),
                "brier": float(np.average((p[idx] - y[idx]) ** 2, weights=w)),
                "log_loss": float(
                    np.average(metrics.cross_entropy(p[idx], y[idx]), weights=w)
                ),
            }
        rows[key] = {
            "by_size": by_size,
            "groups": data,
            "ap": float(np.mean([v["ap"] for v in by_size.values()])),
            "reliability": metrics.calibration(
                p, y, [0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
            ),
        }
    verdict = audit.compare((pred["candidate"] - y) ** 2, (pred["control"] - y) ** 2)
    a, b = rows["control"], rows["candidate"]
    passed = bool(
        verdict["passed"]
        and a["groups"]["all"]["log_loss"] >= b["groups"]["all"]["log_loss"]
        and b["ap"] >= a["ap"]
    )
    return rows, verdict, passed


def run(*, verify=False):
    with threadpool_limits(limits=1):
        z, x, of, y = load()
        pred, coef, folds, err = walk(z, x, of, y)
        scores, check, passed = score(z, y, pred)
    chosen = "candidate" if passed else "control"
    path = net.ROOT / "model.json"
    issued = read(path)["issued_ns"] if path.exists() else time.time_ns()
    model = {
        "schema": "ton-v3-positive-aux-1",
        "parent": pins.BUNDLE,
        "protocol": net.PLAN,
        "cutoff": c.END,
        "latest": int(z.ds.ready.max()),
        "coef": coef[chosen],
        "issued_ns": issued,
        "variant": chosen,
        "execution_allowed": False,
    }
    audit = {
        "scores": scores,
        "paired": check,
        "passed": passed,
        "parent": pins.BUNDLE,
        "max_scalar_diff": err,
        "folds": folds,
        "execution_allowed": False,
        "n_fit": sum(f[2] >= 500 for f in folds),
    }
    if verify:
        from .evidence import NET_AUDIT

        ref = net.load()
        saved = read(net.ROOT / "audit.json", NET_AUDIT)
        require(
            ref["variant"] == chosen
            and np.allclose(model["coef"], ref["coef"], rtol=0, atol=1.0e-8)
            and saved["folds"] == folds
            and saved["passed"] == passed,
            "Different auxiliary fit",
        )
        for k, r in scores.items():
            for section, group in r["groups"].items():
                require(
                    abs(group["brier"] - saved["scores"][k]["groups"][section]["brier"])
                    < 1e-10,
                    "Wrong loss",
                )
        return {
            "ok": True,
            "variant": chosen,
            "cuts": len(folds),
            "values": 2 * len(y),
            "max_abs_diff": err,
            "execution_allowed": False,
        }
    print(c.once(path, encode(model, pretty=True)))
    print(c.once(net.ROOT / "audit.json", encode(audit, pretty=True)))
    print(chosen, err, check)
    for k, item in scores.items():
        print(k, item["groups"]["all"], item["ap"], item["groups"]["v2_selected"])


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    run()
