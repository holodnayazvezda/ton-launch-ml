"""Numerically replay the release from shipped matrices. No downloads or fitting by default."""

from __future__ import annotations

import argparse
import copy
import hashlib
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import metrics
from ton_v3 import evaluate, forest, train
from tonml.core import digest, encode, read, require

from . import audit, choose, fit, matrix, plan, portable


def check(mode):
    cfg, locked, report, stamp = portable.configuration()
    z = matrix.load()
    require(
        report["snapshot"] == digest(matrix.MANIFEST)
        and digest(fit.SHORTLIST) == locked["shortlist"]
        and cfg["examples"] == digest(fit.HOME / "examples.json")
        and digest(audit.SCORES) == report["oof"]
        and fit.LABELS == portable.LABELS,
        "Study mismatch",
    )
    _, trees = portable.models(cfg)
    n = 0
    worst = 0.0
    if mode in ("refit", "walk"):
        ix = np.flatnonzero(z.complete & (z.ready <= c.END))
        require(len(ix) == cfg["fit_tokens"] == 11621, "Training horizon")
        for arm, model in trees.items():
            selected = fit.config(arm)
            x = matrix.project(z, plan.ARMS[arm][0])
            fresh = train.fit(z, ix, selected)
            original = np.array([forest.predict_one(model, v) for v in x])
            actual = train.evaluate(fresh, z, np.arange(len(x)), selected).reshape(
                len(x), 24
            )
            err = float(np.abs(actual - original).max())
            require(err < 1e-12, "Prediction drift")
            n += actual.size
            worst = max(err, worst)
            if mode == "walk":
                pred, log = train.walk(z, selected, label=arm)
                cached = fit.restore(z, "full", arm)
                require(
                    len(log) == 154 and np.allclose(pred, cached, rtol=0, atol=1e-12),
                    "Fold drift",
                )
                n += pred.size
                worst = max(worst, float(np.max(np.abs(pred - cached))))
    if mode in ("backtest", "walk"):
        for arm, d in report["arms"].items():
            require(
                digest(fit.HOME / "full" / arm / "receipt.json") == d, "Missing arm"
            )
        ref, values, params, clock = choose.predictions(z, "full")
        require(report["calibration_clock"] == clock, "Calibration dates changed")
        base = read(audit.PARAMS, report["adjustment"])
        for k, r in params["context"].items():
            require(
                np.allclose(r, base["context"][k], atol=1e-12, rtol=0),
                "Offset mismatch",
            )
        require(
            np.allclose(params["offset"], base["offset"], atol=1e-12, rtol=0),
            "Logit mismatch",
        )
        revised = choose.blend(z, ref, values, locked["methods"])
        with np.load(audit.SCORES, allow_pickle=False) as scores:
            accepted = ref.copy()
            checkz = copy.copy(z)
            checkz.old = ref
            view = metrics.Audit(z.ds)
            for i, k in enumerate(fit.LABELS):
                v = evaluate.assess(checkz, view, i, revised[i])
                known = report["results"][k]
                decision = v["passed"]
                for cut in ("all", "december", "drop10", "omit_august"):
                    require(
                        abs(v["groups"][cut]["delta"] - known["groups"][cut]["delta"])
                        < 1e-12,
                        "Revised losses disagree",
                    )
                for tag in ("week", "issuer"):
                    require(
                        np.allclose(
                            v["ci95"][tag], known["ci95"][tag], atol=1e-12, rtol=0
                        ),
                        "Resampling drift",
                    )
                for subset in (np.ones(len(z.j), dtype=bool), ~fit.dev(z)):
                    mask = subset & ~z.extra["claim"][z.lookup]
                    w = fit.target_weight(z)[mask]
                    delta = (revised[i, mask] - z.target[i, mask]) ** 2 - (
                        ref[i, mask] - z.target[i, mask]
                    ) ** 2
                    if np.average(delta, weights=w) >= 0:
                        decision = False
                require(decision == known["passed"], "Gate mismatch")
                if decision:
                    accepted[i] = revised[i]
            for k, raw, policy in (
                ("reference", ref, "baseline"),
                ("proposed", revised, "raw"),
                ("promoted", accepted, "after_tests"),
            ):
                err = float(np.abs(scores[k] - raw).max())
                require(err < 1e-12, "Archived scores differ")
                n += raw.size
                worst = max(worst, err)
                actual, picks = audit.signals(z, view, raw)
                expected = report["policy"][policy]
                require(
                    np.isclose(
                        actual["simulation"]["end_ton"],
                        expected["simulation"]["end_ton"],
                    )
                    and np.isclose(
                        actual["december_reset"]["end_ton"],
                        expected["december_reset"]["end_ton"],
                    )
                    and all(
                        actual[t] == expected[t]
                        for t in (
                            "selected",
                            "eligible",
                            "loss20",
                            "positive",
                            "nominal20",
                            "unknown",
                        )
                    ),
                    "Selected cohort changed",
                )
                if policy == ("after_tests" if cfg["policy_change"] else "baseline"):
                    require(np.array_equal(scores["selected"], picks), "Watch mismatch")
            require(
                hashlib.sha256(
                    scores["proposed"][:, fit.eligible_dev(z)].astype("<f8").tobytes()
                ).hexdigest()
                == locked["development"],
                "Development commitment mismatch",
            )
    return {
        "ok": True,
        "version": stamp,
        "mode": mode,
        "values": int(n),
        "max_abs_error": worst,
        "execution_allowed": False,
        "training": mode != "backtest",
    }


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=["backtest", "refit", "walk"], default="backtest", nargs="?"
    )
    args = p.parse_args()
    with threadpool_limits(limits=1):
        print(encode(check(args.stage)).decode().strip())
