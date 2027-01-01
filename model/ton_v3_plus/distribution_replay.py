"""Paired distribution scores, including an independently checkable empirical CRPS."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from hashlib import sha256

from tonml.core import digest, encode, read, require

from . import distribution as serve
from . import distribution_fit as fit
from . import grid, partition
from .sources import HOME

OUT = HOME / "distribution"
PIN = "8a73e74e1832c5b96a0b680e5b0d0888fe228472bf287c6da383d95a6a79ea6d"


def load():
    grid.load()
    plan = read(OUT / "design.json", fit.PLAN)
    receipt = read(OUT / "fit.json", PIN)
    require(
        receipt["plan"] == fit.PLAN
        and receipt["code"] == digest(fit.__file__)
        and receipt["serving"] == digest(serve.__file__)
        and plan["time_ns"]
        <= receipt["time_ns"]
        < plan["additional_hours"]["start"] * 10**9
        and plan["grid"] == grid.RULE,
        "Late/different fit",
    )
    raw = (OUT / "forest.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == receipt["sha256"], "Corrupt forest")
    model = json.loads(gzip.decompress(raw))
    serve.validate_support(model)
    require(
        model["config"] == plan["tree"]
        and sha256(encode(model)).hexdigest() == receipt["payload"],
        "Unpinned tree",
    )
    return model, receipt["time_ns"], receipt["sha256"]


def refit():
    from . import grid_replay

    model, _, _ = load()
    train, _ = grid_replay.inputs()
    for (_, modes), row in zip(train, model["states"], strict=True):
        for state, values in zip(row, modes, strict=True):
            require(
                sum(int(f) << bit for bit, f in enumerate(values[0])) == state[1],
                "Training event",
            )
    features = [v for v, _ in train]
    receipt = read(OUT / "fit.json", PIN)
    require(
        sha256(encode(features)).hexdigest() == receipt["features"],
        "Different training covariates",
    )
    recovered = fit.train(model["config"], features, model["group"], model["states"])
    require(encode(recovered) == encode(model), "Forest mismatch")
    print("Reproduced", len(recovered["trees"]), "trees from", len(train), "launches")


def crps(support, w, outcome):
    """E|X-y| - E|X-X'|/2. Sorted support. Linear in support size."""
    import numpy as np

    order = np.argsort(support, kind="stable")
    x = support[order]
    p = w[:, order]
    c = p.cumsum(1)
    first = (p * np.abs(x[None, :] - outcome[:, None])).sum(1)
    half = (p * x * (2 * c - p - 1)).sum(1)
    scores = first - half
    require(np.isfinite(scores).all() and scores.min() >= -1e-12, "Invalid CRPS")
    return scores


def bernoulli(pred, target):
    import numpy as np

    probability = np.where(target, pred, 1.0 - pred)
    require(
        np.isfinite(probability).all()
        and probability.min() >= 0
        and probability.max() <= 1,
        "Probability bounds",
    )
    zero = probability == 0
    return {
        "brier": ((pred - target) ** 2),
        "log": -np.log(np.maximum(probability, 1e-12)),
        "zero": zero,
        "boundary": (pred == 0) | (pred == 1),
    }


def comparison(before, after, meta, bootstrap):
    """Every launch has weight one. CIs resample issuers, preserving all of their rows."""
    import numpy as np

    a = before.reshape(len(meta), -1).mean(1)
    b = after.reshape(len(meta), -1).mean(1)
    delta = b - a
    days = np.array([v[0] for v in meta])
    groups = np.array([v[1] for v in meta])
    result = {
        "reference": float(a.mean()),
        "model": float(b.mean()),
        "difference": float(delta.mean()),
        "reduction_pct": float(100 * (a.mean() - b.mean()) / a.mean())
        if a.mean() > 0
        else None,
    }
    if bootstrap:
        issuers, idx = np.unique(groups, return_inverse=True)
        sizes = np.bincount(idx)
        totals = np.bincount(idx, weights=delta)
        rng = np.random.default_rng(576701)
        sample = rng.integers(len(issuers), size=(4000, len(issuers)))
        means = totals[sample].sum(1) / sizes[sample].sum(1)
        result["delta_ci95_by_creator"] = np.quantile(means, [0.025, 0.975]).tolist()
        if len(set(days)) > 1:
            result["leave_day_out_delta"] = {
                str(d): float(delta[days != d].mean()) for d in np.unique(days)
            }
        result["per_day"] = {
            str(d): {
                "n": int((days == d).sum()),
                "delta": float(delta[days == d].mean()),
            }
            for d in np.unique(days)
        }
    return result


def summarize(q):
    return {
        "mean_brier": float(q["brier"].mean()),
        "zero_for_observed_label": int(q["zero"].sum()),
        "at_boundary": int(q["boundary"].sum()),
        "log_loss": None if q["zero"].any() else float(q["log"].mean()),
        "log_loss_clip_1e_12": float(q["log"].mean()),
        "brier": dict(
            zip(partition.FIELDS, q["brier"].mean((0, 1)).tolist(), strict=True)
        ),
    }


def assess(model, features, states, meta, *, bootstrap):
    import numpy as np
    from threadpoolctl import threadpool_limits

    require(len(features) == len(states) == len(meta), "Mismatched rows")
    if len(meta) == 0:
        return {"n": 0, "scores": None}
    baseline = grid.load()[0]
    support = np.array(model["states"], np.int64)
    future = np.array(states, np.int64)
    stake = np.array(partition.SIZES, float)
    amount = support[:, :, 0] / stake
    actual = future[:, :, 0] / stake
    require(amount.shape == (847, 4) and actual.shape == (len(meta), 4), "Study shape")
    weights = np.array([serve.weights(model, v) for v in features])
    uniform = np.full_like(weights, 1.0 / len(amount))
    leaf_y = (support[:, :, 1, None] >> np.arange(6)) & 1
    truth = (future[:, :, 1, None] >> np.arange(6)) & 1
    p = np.asarray(
        [
            [
                [x[str(size)][field] for field in partition.FIELDS]
                for size in partition.SIZES
            ]
            for x in [partition.view(baseline, v) for v in features]
        ]
    )
    with threadpool_limits(limits=1):
        estim = weights @ amount
        base = uniform @ amount
        leaf = leaf_y.reshape(len(amount), -1)
        model_events = (weights @ leaf).reshape(truth.shape)
        constant_events = (uniform @ leaf).reshape(truth.shape)
    m1 = np.stack([crps(amount[:, j], weights, actual[:, j]) for j in range(4)], 1)
    m0 = np.stack([crps(amount[:, j], uniform, actual[:, j]) for j in range(4)], 1)
    losses = {
        "forest": bernoulli(model_events, truth),
        "projected": bernoulli(p, truth),
        "empirical": bernoulli(constant_events, truth),
    }
    f = losses["forest"]["brier"]
    g = losses["projected"]["brier"]
    # Independent parity check for every serving call, including six-event marginals.
    means = []
    probs = []
    counts = []
    ranks = []
    for v in features:
        result = serve.predict(model, v)
        ordered = [result["by_nanoton"][str(size)] for size in partition.SIZES]
        means.append([a["mean"] for a in ordered])
        probs.append([[a["marginals"][k] for k in partition.FIELDS] for a in ordered])
        counts.append(result["effective_issuers"])
        ranks.append([[a[k] for k in ("q10", "median", "q90")] for a in ordered])
    diff = max(np.max(np.abs(estim - means)), np.max(np.abs(model_events - probs)))
    require(diff < 1e-11, "Portable output mismatch")
    lower, med, upper = np.asarray(ranks).transpose(2, 0, 1)
    pos = estim > 0
    summary = {
        "n": len(features),
        "issuers": len({r[1] for r in meta}),
        "crps": comparison(m0, m1, meta, bootstrap),
        "mse": comparison((base - actual) ** 2, (estim - actual) ** 2, meta, bootstrap),
        "brier_vs_grid": comparison(g, f, meta, bootstrap),
        "positive_brier_vs_grid": comparison(g[:, :, 0], f[:, :, 0], meta, bootstrap),
        "brier_vs_empirical": comparison(
            losses["empirical"]["brier"], f, meta, bootstrap
        ),
        "six_events": {k: summarize(q) for k, q in losses.items()},
        "interval": "Weighted lower quantiles. Inclusive coverage, mass points matter. No nominal confidence guarantee.",
        "effective_issuers_min_med_max": np.quantile(counts, [0, 0.5, 1]).tolist(),
        "predicted_positive_launches": int(pos.any(1).sum()),
        "predicted_positive_sizes": int(pos.sum()),
        "observed_positive_launches": int((actual > 0).any(1).sum()),
        "actual_mean_if_predicted_positive": float(actual[pos].mean())
        if pos.any()
        else None,
        "max_serving_difference": float(diff),
        "by_size": {},
    }
    for j, k in enumerate(partition.SIZES):
        net = actual[:, j]
        signals = pos[:, j]
        summary["by_size"][str(k)] = {
            "crps": comparison(m0[:, j], m1[:, j], meta, False),
            "brier_vs_grid": comparison(g[:, j], f[:, j], meta, False),
            "positive_brier_vs_grid": comparison(g[:, j, 0], f[:, j, 0], meta, False),
            "mse": comparison(
                (base[:, j] - net) ** 2, (estim[:, j] - net) ** 2, meta, False
            ),
            "positive_forecasts": int(signals.sum()),
            "observed_positive": int((net > 0).sum()),
            "positive_overlap": int((signals & (net > 0)).sum()),
            "unknown": int(truth[:, j, 3].sum()),
            "miss": int(truth[:, j, 4].sum()),
            "mean_forecast": float(estim[:, j].mean()),
            "max_forecast": float(estim[:, j].max()),
            "actual_mean": float(net.mean()),
            "coverage_10_90": float(
                ((net >= lower[:, j]) & (net <= upper[:, j])).mean()
            ),
            "below_lower": float((net < lower[:, j]).mean()),
            "above_upper": float((net > upper[:, j]).mean()),
            "median_mae": float(np.abs(net - med[:, j]).mean()),
        }
    return summary


def main():
    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("No online access")

    sys.addaudithook(offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.refit:
        refit()
    from . import distribution_view as view
    from . import grid_replay

    doc = view.report()
    body = (OUT / "outcomes.json.gz").read_bytes()
    require(
        sha256(body).hexdigest() == doc["outcomes"] and digest(__file__) == doc["code"],
        "Outcomes",
    )
    truth = json.loads(gzip.decompress(body))
    _, rows = grid_replay.inputs()
    require(len(truth["states"]) == len(rows) == 606, "Validation sample")
    for (_, modes), row in zip(rows, truth["states"], strict=True):
        for state, values in zip(row, modes, strict=True):
            require(
                sum(int(f) << bit for bit, f in enumerate(values[0])) == state[1],
                "Validation event",
            )
    result = assess(
        load()[0], [v for v, _ in rows], truth["states"], truth["meta"], bootstrap=True
    )

    def verify(a, b):
        if isinstance(a, dict):
            require(a.keys() == b.keys(), "Missing field")
            for k in a:
                verify(a[k], b[k])
        elif isinstance(a, list):
            for x, y in zip(a, b, strict=True):
                verify(x, y)
        elif type(a) is float:
            require(
                math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), "Numerical divergence"
            )
        else:
            require(a == b, "Value discrepancy")

    verify(result, doc["results"])
    print(
        "CRPS and marginal checks verified",
        result["n"],
        result["crps"]["reduction_pct"],
    )


if __name__ == "__main__":
    main()
