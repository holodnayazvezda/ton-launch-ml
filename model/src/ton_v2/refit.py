"""Reproduce the two new heads from the checked design matrices.

Use 'python -m ton_v2.refit --walk' for all 154 purged chronological folds.
This program never overwrites the serving model. It needs the research kit.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import boost, release
from . import kernel as k
from . import market as m
from . import metrics as met

DATA = release.BASE
SIZES = np.asarray(m.SIZES)
RAW_MANIFEST = "9284cefba0752cf6f84bb7c71419ba5d8508419f178cc09a127841a69d0eeafb"
RECIPE = "79fb6bdfa857e03c415b346ba178640d9204e3629a1600ea8169bf404eb31aa2"


def matrix(file, pin):
    require(file.resolve() == file and digest(file) == pin, "Changed matrix")
    with np.load(file, allow_pickle=False) as f:
        return SimpleNamespace(**dict(f))


def source(bundle):
    cfg = read(DATA / "wave1/recipe.json", RECIPE)
    manifest = read(DATA / "corpus/manifest.json", bundle["corpus"])
    raw = read(DATA / "wave4/matrix.json", RAW_MANIFEST)
    d = matrix(DATA / "corpus/oof.npz", manifest["matrix"])
    warm = matrix(DATA / "wave4/all.npz", raw["matrix"])
    d.rowcut = d.cutoff[d.launch]
    d.ready = d.moment[d.launch] + m.READY
    d.weight = 1.0 / np.bincount(d.launch)[d.launch]
    d.active = np.flatnonzero(np.bincount(d.launch, minlength=len(d.moment)))
    d.target = np.minimum(1.0, d.pnl / SIZES[d.stake])
    d.tail = d.pnl * 5 <= -SIZES[d.stake]
    warm.tail = warm.pnl * 5 <= -SIZES[warm.j]
    require(
        d.x.shape == (30937, 127)
        and warm.x.shape == (46491, 168)
        and len(d.active) == 7735
        and len(np.unique(d.rowcut)) == 154
        and np.isfinite(d.x).all()
        and np.isfinite(warm.x).all()
        and len(np.unique(warm.id)) == 11624
        and d.ready.max() <= k.CUTOFF
        and warm.ready.max() <= k.CUTOFF
        and np.all(d.latest <= d.rowcut)
        and np.all(d.ready > d.rowcut)
        and np.array_equal(d.ready, warm.ready[warm.order])
        and np.array_equal(d.tail, warm.tail[warm.order])
        and np.array_equal(d.pnl, warm.pnl[warm.order])
        and np.array_equal(d.stake, warm.j[warm.order])
        and np.allclose(np.bincount(warm.id, weights=warm.weight), 1.0)
        and np.allclose(d.v.sum(axis=1), 1.0)
        and np.all(d.v > 0),
        "Unmatched matrices or timestamp",
    )
    return cfg, d, warm


def posterior(d, ok, risk):
    """Four sizes by seven frozen events. Fixed priors and twelve units of smoothing."""
    if risk:
        prior = np.array(
            [
                [0.005, 0.99, 0.99, 0.40 if j == 0 else 0.05, 0.01, 0.01, 0.005]
                for j in range(4)
            ]
        )
        truth = d.tail
    else:
        size = SIZES[:, None]
        prior = (
            np.tile([0.0, -1.0, -0.32, -0.035, 0.065, 0.32, 0.4], (4, 1))
            - k.e.ADDITIONAL / size
        )
        prior[:, 0] = -k.REFUSAL / SIZES
        prior[:, 1] = -1.0 - k.e.COST / SIZES
        truth = d.target
    z = d.stake[ok] * 7 + d.y[ok]
    return (
        np.bincount(z, weights=truth[ok], minlength=28).reshape((4, 7)) + 12 * prior
    ) / (np.bincount(z, minlength=28).reshape((4, 7)) + 12)


def fit_one(cfg, d, warm, cut):
    train = d.ready <= cut
    n = np.unique(d.launch[train]).size
    cohort = warm.ready <= cut
    base = posterior(d, train, False)
    control = posterior(d, train, True)
    offsets = np.sum(d.v * base[d.stake], axis=1)
    cash = {"kind": "prior"}
    risk = {"kind": "prior"}
    if (
        n >= cfg["min_launches"]
        and np.unique(d.launch[train & (d.target > 0)]).size >= cfg["min_hits"]
    ):
        cash = boost.ridge(
            d.x[train], offsets[train], d.target[train], d.weight[train], False, cfg
        )
    if warm.weight[cohort].sum() >= 499.5:
        risk = boost.ridge(
            warm.x[cohort],
            warm.stress20[cohort],
            warm.tail[cohort],
            warm.weight[cohort],
            True,
            cfg,
        )
    return {"cash": cash, "stress20": risk, "payout_table": base.tolist()}, control


def correction(coeff, x):
    return (
        np.zeros(len(x))
        if coeff["kind"] == "prior"
        else np.clip(x @ coeff["w"], -coeff["limit"], coeff["limit"])
    )


def walk(cfg, d, warm):
    saved = np.full((4, len(d.y)), np.nan)
    seen = 0
    for cut in np.unique(d.rowcut):
        test = np.flatnonzero(d.rowcut == cut)
        subset = warm.order[test]
        require(
            not (d.ready[test] <= cut).any()
            and np.isnan(saved[:, test]).all()
            and (warm.ready[subset] > cut).all(),
            "Overlap",
        )
        models, guide = fit_one(cfg, d, warm, cut)
        base = np.array(models["payout_table"])[d.stake[test]]
        saved[0, test] = np.sum(d.v[test] * base, axis=1)
        saved[1, test] = np.clip(
            saved[0, test] + correction(models["cash"], d.x[test]),
            -1.0 - k.e.COST / SIZES[d.stake[test]],
            1.0,
        )
        saved[2, test] = np.sum(d.v[test] * guide[d.stake[test]], axis=1)
        saved[3, test] = met.apply_offset(
            warm.stress20[subset], correction(models["stress20"], warm.x[subset])
        )
        seen += 1
    require(np.isfinite(saved).all() and seen == 154, "Missing fold")
    audit = met.Audit(d)

    def score(j, y):
        return float(audit.by_launch((saved[j] - y) ** 2).mean())

    quality, chosen, _, _, eligible = audit.rankings(saved[1], cash=True)
    selected = chosen[eligible[quality[eligible] > 0]]
    return saved, {
        "splits": seen,
        "eligible": len(eligible),
        "watch": len(selected),
        "positive": int(sum(d.pnl[selected] > 0)),
        "nominal": int(sum(d.y[selected] >= 5)),
        "roi_base": score(0, d.target),
        "roi": score(1, d.target),
        "risk_base": score(2, d.tail),
        "risk": score(3, d.tail),
    }


def check_equal(a, b):
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    require(
        x.shape == y.shape
        and np.isfinite(x).all()
        and np.allclose(x, y, rtol=1e-9, atol=1e-10),
        "Refit does not match signed-off coefficients",
    )
    return float(np.max(np.abs(x - y)))


def run(full=False, export=None):
    bundle, _ = release.payload()
    cfg, d, warm = source(bundle)
    model, control = fit_one(cfg, d, warm, k.CUTOFF)
    errors = [
        check_equal(control, bundle["comparators"]["stress_table"]),
        check_equal(model["payout_table"], bundle["models"]["payout_table"]),
    ]
    for name in ("cash", "stress20"):
        orig = bundle["models"][name]
        require(
            model[name]["kind"] == orig["kind"] == "ridge"
            and math.isclose(model[name]["limit"], orig["limit"]),
            "Invalid type",
        )
        errors.append(check_equal(model[name]["w"], orig["w"]))
    result = {
        "model": release.BUNDLE,
        "ok": True,
        "max_gap": max(errors),
        "cash_rows": len(d.y),
        "risk_rows": len(warm.x),
        "execution_allowed": False,
    }
    if full:
        from . import evidence

        card = evidence.card()
        saved, scores = walk(cfg, d, warm)
        ref = matrix(DATA / "runtime/oof_predictions.npz", card["oof_file"])
        scores["max_oof_gap"] = check_equal(saved, ref.forecasts)
        dev = card["development"]
        require(
            all(
                math.isclose(dev[key], scores[key], rel_tol=1e-9, abs_tol=1e-10)
                for key in (
                    "positive",
                    "nominal",
                    "roi",
                    "risk",
                    "risk_base",
                    "roi_base",
                )
            )
            and dev["offers"] == scores["watch"],
            "Score reconstruction",
        )
        result["walk"] = scores
    if export:
        with Path(export).open("xb") as stream:
            stream.write(
                encode(
                    {
                        "for_research": True,
                        "execution_allowed": False,
                        "source": release.BUNDLE,
                        "models": model,
                    },
                    pretty=True,
                )
            )
    return result


def offline(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Network disabled")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--walk", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    sys.addaudithook(offline)
    with threadpool_limits(limits=1):
        print(encode(run(args.walk, args.export), pretty=True).decode(), end="")
