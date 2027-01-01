"""Cross-check the published +15 training matrices, serving layout and policy.

No fitting, network, new outcomes or updates to artifacts. The check starts
at the shipped snapshot, not at the unavailable raw historical archive.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

import numpy as np
from ton_v2 import corpus, history, market
from ton_v3 import dataset
from ton_v3_plus import audit, fit, matrix, portable, visible
from tonml.core import digest, require


def chronology(z):
    """Check membership, maturity and identity independently of the fold builder."""
    activation = z.ready - market.READY
    d = z.ds
    require(
        len(set(z.key)) == len(activation)
        and np.array_equal(activation[z.lookup], d.moment[d.launch])
        and np.array_equal(z.key[z.lookup], d.key[d.launch])
        and (z.latest <= z.cut).all()
        and (z.cut < activation).all(),
        "Launch identity or feature clock drift",
    )
    seen = np.zeros(len(activation), dtype=bool)
    votes = np.zeros(len(z.j), dtype=bool)
    sizes = []
    for cut, train, test, take, back in dataset.folds(z):
        require(
            np.array_equal(train, np.flatnonzero(z.complete & (z.ready <= cut)))
            and np.all(cut < activation[test])
            and np.all(z.cut[test] == cut)
            and np.array_equal(take, np.flatnonzero(d.rowcut == cut))
            and np.array_equal(test[back], z.lookup[take])
            and not (seen[test].any() or votes[take].any()),
            f"Temporal leakage or repeated launch at cut {cut}",
        )
        seen[test] = True
        votes[take] = True
        sizes.append(len(train))
    require(
        votes.all() and seen.sum() == len(d.active) == len(np.unique(z.lookup)),
        "Missing out-of-fold predictions",
    )
    return {
        "folds": len(sizes),
        "smallest_train": min(sizes),
        "largest_train": max(sizes),
        "oof_launches": int(seen.sum()),
        "oof_profiles": len(votes),
        "min_cut_to_activation_seconds": int((activation[z.lookup] - d.rowcut).min()),
    }


def targets(z):
    """Rebuild the six labels per valid stake from archived P/L and event codes."""
    d = z.ds
    size = dataset.SIZES[z.j]
    expected = np.stack(
        (
            np.minimum(1, d.pnl / size),
            5 * d.pnl <= -size,
            d.y >= 5,
            d.y == 0,
            d.pnl > 0,
            d.y == 6,
        )
    )
    weights = fit.target_weight(z)
    require(
        fit.LABELS == portable.LABELS == ("roi", "risk", "gain", "failed", "positive", "robust")
        and np.array_equal(z.target, expected)
        and np.array_equal(z.Y[z.lookup, :, z.j].T, expected)
        and np.unique(z.lookup * len(market.SIZES) + z.j).size == len(z.j)
        and np.allclose(np.bincount(d.launch, weights=weights)[d.active], 1, atol=1e-12, rtol=0),
        "Label order, duplicate stake or launch weighting drift",
    )
    return weights


def feature_layout(z, cfg):
    """Replay the portable vector assembler on every exported training row."""
    result = {}
    split = dataset.ENDS["intent"]
    for name, spec in cfg["trees"].items():
        view = spec["view"]
        require(view != "instant", "Eager wallet features cannot be served")
        x = matrix.project(z, view)
        require(x.shape == (len(z.key), spec["width"]), "Wrong serving width")
        for i, row in enumerate(z.views["peers"]):
            values = visible.vector(
                view,
                row[:split],
                row[split:],
                tuple(z.extra["burst"][i]),
                tuple(z.extra["activity"][i]),
                tuple(z.extra["wallet"][i]),
            )
            require(np.array_equal(values, x[i]), f"Feature order mismatch in {name}, row {i}")
        result[name] = {"width": x.shape[1], "rows": len(x), "trees": spec["n_trees"]}
    return result


def selection(z, scores):
    """Compare every shared scalar forecast, then the ordered (token, stake) picks."""
    folds = history.payload("folds")
    inputs = history.payload("inputs")
    chosen = []
    eligible = 0
    d = z.ds
    # V3 revises the miss head and V3+ revises the probability of profit.
    # These four other estimates must match the independent scalar V2 replay.
    fields = ("expected_capped_roi", "p_stressed_loss20", "p_up20", "p_up20_delay_5_10")
    expected = scores["promoted"][[0, 1, 2, 5]]
    actual = np.full_like(expected, np.nan)
    remaining = {(launch, market.KEYS[z.j[k]]): k for k, launch in enumerate(d.launch)}
    for sample, i in zip(inputs, d.active, strict=True):
        require(
            sample["token"] == d.key[i] and sample["t0"] == d.moment[i],
            "Unmatched historical launch",
        )
        replay = history.forward(sample, folds[str(sample["cut"])])
        for stake, profile in replay["profiles"].items():
            index = remaining.pop((i, stake), None)
            require(index is not None, "Duplicate or foreign historical profile")
            actual[:, index] = [profile[name] for name in fields]
        decision = replay["decision"]
        eligible += decision["reason"] != "warmup"
        if decision["state"] == "watch":
            chosen.append((sample["token"], decision["stake_nanoton"]))
    error = float(np.max(np.abs(actual - expected)))
    require(not remaining and error < 1e-12, "Historical profile values changed")
    picks = scores["selected"]
    require(
        (picks >= 0).all()
        and (picks < len(z.j)).all()
        and chosen == [(d.key[d.launch[k]], market.SIZES[z.j[k]]) for k in picks],
        "Historical token, order or stake differs from the exported policy",
    )
    return {"eligible": eligible, "watch": len(chosen), "max_profile_error": error}


def run():
    cfg, _, report, _ = portable.configuration()
    z = matrix.load()
    require(
        cfg["enabled"] == ["positive"]
        and cfg["policy_change"] is False
        and not cfg["trading_signal"]
        and not cfg["execution_allowed"]
        and cfg["fit_tokens"] == int(z.complete.sum())
        and cfg["latest_maturity"] == z.ready[z.complete].max() <= cfg["cutoff"]
        and digest(audit.SCORES) == report["oof"],
        "Unexpected release policy, cutoff or scores",
    )
    timing = chronology(z)
    weights = targets(z)
    layout = feature_layout(z, cfg)
    with np.load(audit.SCORES, allow_pickle=False) as scores:
        ref, updated = scores["reference"], scores["promoted"]
        changed = [
            name for i, name in enumerate(fit.LABELS) if not np.array_equal(ref[i], updated[i])
        ]
        require(
            changed == cfg["enabled"] and np.array_equal(updated[4], scores["proposed"][4]),
            "Unexpected change to a published output",
        )
        policy = selection(z, scores)
        brier = {
            label: float(np.average((p[4] - z.target[4]) ** 2, weights=weights))
            for label, p in (("v3", ref), ("v3_plus", updated))
        }
        original = report["results"]["positive"]["groups"]["all"]
        require(
            abs(brier["v3"] - original["old"]) < 1e-12
            and abs(brier["v3_plus"] - original["mean"]) < 1e-12,
            "Brier score mismatch",
        )
    return {
        "launches": len(z.key),
        "fit_tokens": cfg["fit_tokens"],
        "tensor_shape": list(z.Y.shape),
        "targets": list(fit.LABELS),
        "stake_nanoton": list(market.SIZES),
        "trees": layout,
        **timing,
        **policy,
        "changed_outputs": changed,
        "brier_positive": brier,
        "execution_allowed": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    sys.addaudithook(corpus.offline)
    print(json.dumps(run(), indent=2, allow_nan=False))
