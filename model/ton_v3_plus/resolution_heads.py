"""Paired economic refits for 154 rolling cuts and a later static cohort."""

from __future__ import annotations

import numpy as np

from ton_v2 import corpus, metrics, refit, release
from ton_v3 import cash_train, train
from tonml.core import digest, read, require

from . import audit, choose, fee_refit, fit, matrix, parent_fee, plan
from . import resolution_design as spec

VECTORS = spec.OUT / "features.npz"
PROOF = spec.OUT / "inputs.json"
SHAPES = {"x127": 127, "x168": 168, "genesis": 467, "returns": 356}
TOL = 1e-10


def validate(z, rows):
    n = len(rows)
    require(
        set(z) == set(SHAPES) | {"id", "j", "stress20"} and n == 2008,
        "Feature-only snapshot",
    )
    require(
        all(v.dtype.kind in "fiu" and np.isfinite(v).all() for v in z.values()),
        "Bad late vector",
    )
    for k in ("id", "j"):
        require(
            np.array_equal(z[k], [r[k] for r in rows]) and z[k].dtype.kind in "iu",
            "Different profiles",
        )
    require(
        np.array_equal(z["j"], np.tile(np.arange(4), n // 4))
        and len(np.unique(z["id"])) == n // 4
        and (z["id"].reshape(-1, 4) == z["id"][::4, None]).all(),
        "Broken launch",
    )
    require(
        z["stress20"].shape == (n,)
        and np.all((z["stress20"] > 0) & (z["stress20"] < 1)),
        "Stress offset",
    )
    for k, width in SHAPES.items():
        vec = z[k]
        require(vec.shape == (n, width), "Wrong feature width")
        if k in fee_refit.ARMS:
            require(
                (vec.reshape(-1, 4, width) == vec[::4, None, :]).all(),
                "Token vector depends on size",
            )
    require(all(r["t"] >= corpus.END for r in rows), "Post-cutoff validation only")


def late_predict(cfg, z, w, columns, rows):
    j = columns["j"]
    law = np.asarray([r["law"] for r in rows], float)
    require(
        law.shape == (len(rows), 7)
        and law.min() > 0
        and abs(law.sum(1) - 1).max() < TOL,
        "Bad event distribution",
    )
    final, _ = refit.fit_one(cfg, z.ds, w, corpus.END)
    base = np.array(final["payout_table"])[j]
    roi = np.clip(
        np.sum(law * base, axis=1) + refit.correction(final["cash"], columns["x127"]),
        -1.0 - corpus.COST / refit.SIZES[j],
        1.0,
    )
    risk = metrics.apply_offset(
        columns["stress20"], refit.correction(final["stress20"], columns["x168"])
    )
    table, last, _, _ = cash_train.posterior(z, corpus.END)
    positive = np.sum(law * table[j], axis=1)
    ids = np.flatnonzero(z.complete & (z.ready <= corpus.END))
    require(
        last <= corpus.END and len(ids) == 11621 and z.ready.max() <= corpus.END,
        "Roll-forward leak",
    )
    members = {}
    for arm in fee_refit.ARMS:
        recipe = fit.config(arm)
        x = matrix.project(z, plan.ARMS[arm][0])
        weight = np.asarray(recipe["weights"])
        require(
            not recipe["center"]
            and weight.shape == (6,)
            and weight.min() > 0
            and columns[arm].shape[1] == x.shape[1],
            "Different tree recipe",
        )
        forest = train.fit(z, ids, recipe)
        pred = forest.predict(columns[arm][::4])
        members[arm] = pred.reshape(len(rows) // 4, 6, 4)[:, 4, :].ravel() / weight[4]
    method = read(fee_refit.LOCK)["methods"]["positive"]
    require(set(method["members"]) == set(fee_refit.ARMS), "Wrong recipe")
    mean = np.mean([members[k] for k in method["members"]], axis=0)
    plus = choose.bound(
        mean, positive, 4, method["weight"], corpus.COST / refit.SIZES[j]
    )
    require(
        all(np.isfinite(v).all() for v in (plus, risk, roi, positive)),
        "Nonfinite output",
    )
    return {"roi": roi, "risk": risk, "v3": positive, "plus": plus}


def historical(cfg, q, new):
    with np.load(audit.SCORES, allow_pickle=False) as store:
        expected = store["reference"]
        known = store["selected"]
    parent, folds = parent_fee.forecast(cfg, q, q.ds, new, expected)
    require(len(folds) == 154, "Missing economic refit")
    tree = {
        name: fee_refit.load(q, name, digest(fee_refit.LOCK)) for name in fee_refit.ARMS
    }
    proposal = choose.blend(q, parent, tree, read(fee_refit.LOCK)["methods"])
    promoted = parent.copy()
    promoted[4] = proposal[4]
    return {"reference": parent, "promoted": promoted, "selected": known}


def compute(cfg, z, q, new, rows):
    proof = read(PROOF)
    require(
        proof["plan"] == digest(spec.DESIGN)
        and proof["features"] == digest(VECTORS)
        and proof["code"] == digest(__file__)
        and proof["late"] == read(spec.DESIGN)["inputs"]["late"],
        "Feature source changed",
    )
    with np.load(VECTORS, allow_pickle=False) as archive:
        cols = dict(archive)
    validate(cols, rows)
    # This first pass must recover the original, observed live function on the late covariates.
    _, _, old_warm = refit.source(release.payload()[0])
    base = late_predict(cfg, z, old_warm, cols, rows)
    diffs = {k: float(np.abs(a - [r[k] for r in rows]).max()) for k, a in base.items()}
    require(max(diffs.values()) < TOL, "Wrong late reference")
    # The archived labels have not entered the construction of any predictor.
    updated = late_predict(cfg, q, new, cols, rows)
    summary = {
        "inputs": digest(PROOF),
        "algorithm": digest(__file__),
        "checked_values": len(rows) * len(base),
        "original_max_abs_error": diffs,
        "max_change": {
            k: float(np.max(np.abs(updated[k] - a))) for k, a in base.items()
        },
        "through": int(corpus.END),
    }
    return historical(cfg, q, new), updated, summary
