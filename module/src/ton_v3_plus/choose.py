"""One pre-December decision. Raw December predictions are not needed."""

from __future__ import annotations

import hashlib
import itertools
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import economics
from ton_v3 import dataset as ds
from ton_v3 import train
from tonml.core import digest, encode, read, require

from . import adjust, calibrate, fit, matrix
from .sources import HOME

CANDIDATE = HOME / "candidate.json"
BLENDS = (0.10, 0.25, 0.50, 0.75)


def bound(y, before, i, beta, costs):
    if not beta:
        return before
    q = before * (1 - beta) + beta * y
    if i == 0:
        return np.clip(q, -1.0 - costs, 1.0)
    return np.clip(q, 1e-5, 1.0 - 1e-5)


def blend(z, ref, values, methods):
    cost = economics.COST / ds.SIZES[z.j]
    result = ref.copy()
    for i, name in enumerate(fit.LABELS):
        rule = methods[name]
        if rule["weight"]:
            avg = np.mean([values[k][i] for k in rule["members"]], axis=0)
            result[i] = bound(avg, ref[i], i, rule["weight"], cost)
    return result


def predictions(z, phase):
    shortlist = read(fit.SHORTLIST)
    require(
        shortlist["protocol"] == matrix.PIN
        and shortlist["features"] == digest(matrix.MANIFEST),
        "Unknown shortlist",
    )
    v3 = fit.reference(z)
    d = fit.dev(z)
    values = {k: fit.restore(z, phase, k) for k in shortlist["refit"]}
    through = train.DEV_END if phase == "refine" else c.END
    extras, params, history = calibrate.walk(z, v3, through=through)
    values.update(extras)
    if phase == "refine":
        require(
            all(np.isnan(q[:, ~d]).all() for q in values.values()),
            "Out-of-scope predictions",
        )
    return v3, values, params, history


def lock(z):
    shortlist = read(fit.SHORTLIST)
    v3, values, _, _ = predictions(z, "refine")
    d = fit.eligible_dev(z)
    base = fit.losses(z, v3, d)
    cost = economics.COST / ds.SIZES[z.j[d]]
    weight = fit.target_weight(z)[d]
    v = v3[:, d]
    w = weight / weight.sum()
    require(
        int(z.ds.moment[z.ds.launch[d]].max()) < train.DEV_END, "Selection boundary"
    )
    losses = {k: fit.losses(z, q, d).tolist() for k, q in values.items()}
    active = tuple(sorted([*shortlist["selectable"], *calibrate.NAMES]))
    trials = []
    for n in (1, 2):
        for members in itertools.combinations(active, n):
            avg = np.mean([values[k][:, d] for k in members], axis=0)
            for beta in BLENDS:
                pred = np.vstack(
                    [bound(avg[i], v[i], i, beta, cost) for i in range(len(base))]
                )
                scores = (pred - z.target[:, d]) ** 2 @ w
                trials.append((members, beta, scores))
    # Compare every feasible shared tree budget, allowing cheap calibration on top.
    candidates = []
    for count in range(3):
        for forest in itertools.combinations(sorted(shortlist["selectable"]), count):
            available = set(forest) | set(calibrate.NAMES)
            methods = {}
            for i, name in enumerate(fit.LABELS):
                options = [(float(base[i]), 0.0, ())]
                options.extend(
                    (float(score[i]), beta, grp)
                    for grp, beta, score in trials
                    if set(grp) <= available
                )
                best, alpha, part = min(options)
                methods[name] = {"weight": alpha, "members": list(part), "loss": best}
            quality = float(
                np.mean(
                    [
                        methods[name]["loss"] / base[i]
                        for i, name in enumerate(fit.LABELS)
                    ]
                )
            )
            candidates.append((quality, count, forest, methods))
    quality, _, winners, rules = min(candidates)
    pred = blend(z, v3, values, rules)
    totals = fit.losses(z, pred, d)
    require(
        np.allclose(totals, [r["loss"] for r in rules.values()], rtol=0, atol=1e-12),
        "Winner mismatch",
    )
    for k in np.flatnonzero(d)[::199]:
        old = v3[:, k]
        current = {m: q[:, k] for m, q in values.items()}
        py = [
            adjust.revise(i, old[i], current, rules[name], ds.SIZES[z.j[k]])
            for i, name in enumerate(fit.LABELS)
        ]
        require(np.max(np.abs(py - pred[:, k])) < 1e-12, "Vector blend mismatch")
    meta = {
        "protocol": matrix.PIN,
        "shortlist": digest(fit.SHORTLIST),
        "proofs": {
            k: digest(HOME / "refine" / k / "receipt.json") for k in shortlist["refit"]
        },
        "source": {k.__name__: digest(k.__file__) for k in (calibrate, adjust, fit)},
        "selection_code": digest(__file__),
        "through_exclusive": train.DEV_END,
        "max_maturity": int(z.ds.ready[d].max()),
        "max_test_time": int(z.ds.moment[z.ds.launch[d]].max()),
        "v3": base.tolist(),
        "standalone": losses,
        "candidates_per_head": len(trials) + 1,
        "quality": quality,
        "methods": rules,
        "trees": list(winners),
        "development": hashlib.sha256(pred[:, d].astype("<f8").tobytes()).hexdigest(),
        "created_ns": read(CANDIDATE)["created_ns"]
        if CANDIDATE.exists()
        else time.time_ns(),
        "execution_allowed": False,
        "trading_signal": False,
    }
    print(c.once(CANDIDATE, encode(meta, pretty=True)), winners)
    for i, (name, method) in enumerate(rules.items()):
        print(
            name,
            method["members"],
            method["weight"],
            "relative %",
            round(100 * (1 - totals[i] / base[i]), 4),
        )
    return meta


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    with threadpool_limits(limits=1):
        lock(matrix.load())
