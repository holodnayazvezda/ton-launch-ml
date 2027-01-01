"""Paired test of buyer histories. No order placement or on-chain request."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import flow_design as d
from .sources import check_write

PIN = "af05e6df09aeb07c613d5d6c7434f77d5855fe3152249368b054df3bb15f5407"
ARMS = ("base", "retained", "buyers", "all", "coverage")
TASKS = ("buy", "positive", "loss20", "reserve")


def evidence():
    cfg = read(d.DESIGN, PIN)
    require(cfg["source"] == digest(d.__file__), "Protocol change")
    pack = json.loads(gzip.decompress(d.EVIDENCE.read_bytes()))
    require(
        pack["design"] == PIN and pack["receipt"] == digest(d.OUT / "summary.json"),
        "Input provenance",
    )
    for age in ("15", "80"):
        part = pack["data"][age]
        u, v = part["train"], part["test"]
        require(
            [len(u), len(v)] == cfg["cohorts"][age]
            and max(q["t0"] for q in u) + 245 < min(q["t0"] for q in v),
            "Split leakage",
        )
        require(
            all(
                len(r["x"]) == (8 if age == "80" else 17)
                and "2026-12-13" <= r["day"] < "2026-12-28"
                for r in u
            ),
            "Training calendar",
        )
        require(
            all("2026-12-28" <= r["day"] <= "2026-12-31" for r in v), "Test calendar"
        )
    return pack


def names(arm, groups):
    if arm == "coverage":
        # Additional negative control, registered before fetching the missing
        # historical pages. Keep the local curve features, plus access only.
        return [
            *groups["retained"],
            "balance_coverage",
            "funding_coverage",
            "history_coverage",
            "issuer_history_known",
            "issuer_balance_known",
        ]
    return [k for group in ARMS[1 : ARMS.index(arm) + 1] for k in groups[group]]


def imputation(train, fields):
    """Fit imputation and column selection on training values alone."""
    means = {}
    indicators = []
    for field in fields:
        values = [r["f"][field] for r in train if r["f"][field] is not None]
        if values:
            means[field] = math.fsum(values) / len(values)
            if len(values) < len(train):
                indicators.append(field)
    return {"columns": list(means), "means": means, "missing": indicators}


def design(rows, schema):
    def one(row):
        f = row["f"]
        x = row["x"] + [
            schema["means"][k] if f[k] is None else f[k] for k in schema["columns"]
        ]
        return x + [int(f[k] is None) for k in schema["missing"]]

    result = np.array([one(r) for r in rows], float)
    require(result.ndim == 2 and np.isfinite(result).all(), "Nonfinite input")
    return result


def normalized(x, mu, sd):
    return np.clip((x - mu) / sd, -5, 5)


def fit(train, task, fields):
    schema = imputation(train, fields)
    x = design(train, schema)
    y = np.array([r["y"][task] for r in train], float)
    require(set(y) == {0.0, 1.0}, "Expected binary target")
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-10] = 1.0
    z = normalized(x, mu, sd)

    def cost(b):
        eta = b[0] + z @ b[1:]
        error = expit(eta) - y
        loss = (np.logaddexp(0.0, eta) - y * eta).sum() + 5.0 * (b[1:] @ b[1:])
        jac = np.r_[error.sum(), error @ z + 10.0 * b[1:]]
        return float(loss), jac

    init = np.zeros(1 + z.shape[1])
    opt = minimize(
        cost, init, jac=True, method="BFGS", tol=1e-8, options={"maxiter": 500}
    )
    require(np.max(np.abs(opt.jac)) < 1e-5, "No stationary fit")
    prob = expit(opt.x[0] + z @ opt.x[1:])
    require(abs(float(prob.mean() - y.mean())) < 1e-6, "Training probability mean")
    return {
        "schema": schema,
        "center": mu.tolist(),
        "scale": sd.tolist(),
        "coef": opt.x.tolist(),
        "train": len(y),
        "events": int(y.sum()),
        "q90": float(np.quantile(prob, 0.9, method="higher")),
    }


def predict(model, rows):
    x = design(rows, model["schema"])
    z = normalized(x, np.array(model["center"]), np.array(model["scale"]))
    p = expit(model["coef"][0] + z @ model["coef"][1:])
    require(np.isfinite(p).all(), "Probability overflow")
    return p


def train(pack):
    result = {}
    for age in ("15", "80"):
        rows = pack["data"][age]["train"]
        result[age] = {}
        for task in TASKS[: 4 if age == "80" else 3]:
            use = [r for r in rows if r["y"][task] is not None]
            require(all(r["day"] < "2026-12-28" for r in use), "Late row")
            result[age][task] = {
                arm: fit(use, task, names(arm, pack["roles"])) for arm in ARMS
            }
    return result


def ci95(delta, groups, n=4000):
    """Resample whole issuers; recompute the launch-weighted paired mean."""
    _, inv = np.unique(groups, return_inverse=True)
    total = np.bincount(inv, weights=delta)
    size = np.bincount(inv)
    rng = np.random.default_rng(1711)
    q = rng.integers(len(size), size=(n, len(size)))
    draws = total[q].sum(1) / size[q].sum(1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def comparison(a, b, y, groups, days, external):
    before = (b - y) ** 2
    delta = (a - y) ** 2 - before
    old = float(before.mean())
    keep = [str(k) for k in np.unique(days)]
    return {
        "brier_delta": float(delta.mean()),
        "reduction_pct": -100 * float(delta.mean()) / old if old else None,
        "issuer_ci95": ci95(delta, groups),
        "omit_day": {s: float(delta[days != s].mean()) for s in keep},
        "buyers_delta": float(delta[external].mean()) if external.any() else None,
        "no_buyers_delta": float(delta[~external].mean())
        if (~external).any()
        else None,
    }


def stats(model, p, y, rows):
    pos = p >= model["q90"]
    net = [
        r["net"] / 1e9
        for r, k in zip(rows, pos, strict=True)
        if k and r["net"] is not None
    ]
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "ap": float(average_precision_score(y, p)),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
        "estimated": float(p.mean()),
        "actual": float(y.mean()),
        "q90_training": model["q90"],
        "top": {
            "n": int(pos.sum()),
            "events": int(y[pos].sum()),
            "cash_n": len(net),
            "positive": sum(v > 0 for v in net),
            "loss20": sum(v <= -0.2 for v in net),
            "net_mean": math.fsum(net) / len(net) if net else None,
        },
    }


def evaluate(pack, models):
    q = {}
    for age in ("15", "80"):
        q[age] = {}
        for task, arms in models[age].items():
            test = [r for r in pack["data"][age]["test"] if r["y"][task] is not None]
            y = np.array([r["y"][task] for r in test], float)
            external = np.array([r["f"]["no_buyers"] == 0 for r in test])
            groups = np.array([r["g"] for r in test])
            days = np.array([r["day"] for r in test])
            p = {key: predict(model, test) for key, model in arms.items()}
            summary = {
                key: stats(model, p[key], y, test) for key, model in arms.items()
            }
            contrasts = {
                a + "_vs_" + b: comparison(p[a], p[b], y, groups, days, external)
                for a, b in (
                    ("retained", "base"),
                    ("buyers", "retained"),
                    ("all", "buyers"),
                    ("all", "retained"),
                    ("all", "base"),
                    ("coverage", "retained"),
                    ("all", "coverage"),
                )
            }
            q[age][task] = {
                "n": len(test),
                "events": int(y.sum()),
                "active": int(external.sum()),
                "issuers": len(set(groups)),
                "arms": summary,
                "comparisons": contrasts,
            }
    return q


def close(a, b):
    if isinstance(a, dict):
        require(isinstance(b, dict) and set(a) == set(b), "Field mismatch")
        for key in a:
            close(a[key], b[key])
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), "Length mismatch")
        for x, y in zip(a, b, strict=True):
            close(x, y)
    elif type(a) is float:
        require(math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-9), "Numeric mismatch")
    else:
        require(a == b, "Value mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    require(not args.refit or args.verify, "Use --verify --refit to reproduce")
    pack = evidence()
    with threadpool_limits(limits=1):
        info = {
            "design": PIN,
            "input": digest(d.EVIDENCE),
            "algorithm": digest(Path(__file__)),
            "execution_allowed": False,
            "promotion": False,
        }
        if args.verify:
            models = read(d.MODEL)
            close(info, {k: models[k] for k in info})
            params = models["params"]
            if args.refit:
                close(params, train(pack))
        else:
            params = train(pack)
            check_write(d.MODEL, encode({**info, "params": params}, pretty=True))
        result = evaluate(pack, params)
    report = {**info, "weights": digest(d.MODEL), "results": result}
    if args.verify:
        close(read(d.REPORT), report)
    else:
        check_write(d.REPORT, encode(report, pretty=True))
    for age, res in result.items():
        for label, r in res.items():
            a = r["comparisons"]["all_vs_base"]
            print(
                age,
                label,
                r["events"],
                r["n"],
                [round(r["arms"][arm]["brier"], 7) for arm in ARMS],
                round(a["reduction_pct"], 2),
                [round(x, 6) for x in a["issuer_ci95"]],
            )
    print("verified" if args.verify else "stored", digest(d.REPORT))


if __name__ == "__main__":

    def guard(ev, args):
        if ev.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(guard)
    main()
