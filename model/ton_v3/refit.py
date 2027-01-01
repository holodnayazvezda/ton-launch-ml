"""Compare portable trees with a clean fit. No files are modified by this command."""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import context_train, evaluate, forest, runtime, train
from . import dataset as ds


def check(stage):
    spec = read(ds.ROOT / "selection.json", forest.SELECTED)
    config, stamp = runtime.load_config()
    report = read(ds.ROOT / "audit/development.json", config["audit"])
    require(
        digest(ds.ROOT / "tokens.json") == spec["matrix"]
        and digest(context_train.OUT / "manifest.json") == spec["context"],
        "Drift in input",
    )
    require(stage in ("walk", "refit", "backtest"), "Unknown verification")
    with threadpool_limits(limits=1):
        z = context_train.extend(ds.load())
        fitted, _ = forest.load(runtime.HOME / "forest.json", runtime.FOREST_PIN)
        maximum = 0.0
        n = 0
        if stage in ("refit", "walk"):
            train_rows = np.flatnonzero(z.complete)
            for name, cfg in spec["arms"].items():
                model = train.fit(z, train_rows, cfg)
                indices = np.arange(len(z.ready))
                expected = train.evaluate(model, z, indices, cfg).reshape(
                    len(indices), -1
                )
                actual = np.array(
                    [forest.predict_one(fitted[name], x) for x in z.views[cfg["view"]]]
                )
                err = float(np.max(np.abs(actual - expected)))
                require(err <= 1e-10, "Export mismatch")
                maximum = max(maximum, err)
                n += expected.size
                if stage == "walk":
                    saved, proof = train.load(name, "full")
                    matrix, log = train.walk(z, cfg)
                    require(
                        proof["folds"] == log
                        and np.allclose(saved, matrix, rtol=0, atol=1e-10),
                        "Walk-forward mismatch",
                    )
                    maximum = max(maximum, float(np.max(np.abs(saved - matrix))))
                    n += saved.size
        if stage in ("walk", "backtest"):
            from ton_v2 import metrics

            audit = metrics.Audit(z.ds)
            proposed, pins = evaluate.combine_folds(z)
            require(pins == report["fold_evidence"], "Changed fold files")
            use = z.old.copy()
            for i, head in enumerate(evaluate.combine.NAMES):
                group = evaluate.assess(z, audit, i, proposed[i])
                orig = report["scores"][head]
                require(
                    group["passed"] == orig["passed"]
                    and group["failed_checks"] == orig["failed_checks"]
                    and np.allclose(
                        [group["groups"][k]["delta"] for k in group["groups"]],
                        [orig["groups"][k]["delta"] for k in group["groups"]],
                        rtol=0,
                        atol=1e-12,
                    ),
                    "Promotion changed",
                )
                if group["passed"]:
                    use[i] = proposed[i]
            for tag, Q in (("v2", z.old), ("candidate", proposed), ("selected", use)):
                require(
                    encode(evaluate.policy(z, audit, Q))
                    == encode(report["policies"][tag]),
                    "Policy audit mismatch",
                )
            n += int(use.size)
    return {
        "ok": True,
        "mode": stage,
        "bundle": stamp,
        "verified_values": int(n),
        "max_abs_diff": maximum,
        "cuts": 154 if stage != "refit" else 0,
        "execution_allowed": False,
    }
