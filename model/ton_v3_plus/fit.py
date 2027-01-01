"""Time-split experiments. All training is offline, single-threaded per worker."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v3 import cash_train, evaluate, runtime, train
from ton_v3 import dataset as ds
from tonml.core import digest, encode, read, require

from . import matrix, plan
from .sources import HOME

SHORTLIST = HOME / "shortlist.json"
LABELS = tuple(plan.spec()["outputs"])


def reference(z):
    fourth, _ = evaluate.combine_folds(z)
    positive, _, _ = cash_train.walk(z)
    require(runtime.load_config()[0]["enabled"] == ["failed"], "V3 promotion change")
    result = np.vstack((z.old[:3], fourth[3], positive, z.ds.v[:, 6]))
    require(
        np.isfinite(result).all() and (result[1:] > 0).all() and (result[1:] < 1).all(),
        "V3 range",
    )
    return result


def config(name):
    _view, leaf, mode, seed = plan.ARMS[name]
    spec = plan.spec()
    return train.spec(
        view="plus",
        depth=spec["depth"],
        leaf=leaf,
        count=spec["trees"],
        features=spec["features"],
        weights=plan.WEIGHTS[mode],
        seed=seed,
    )


def dev(z):
    return z.ds.moment[z.ds.launch] < train.DEV_END


def eligible_dev(z):
    # Targets for very late November launches can mature in December.
    return dev(z) & (z.ds.ready <= train.DEV_END)


def target_weight(z):
    n = np.bincount(z.ds.launch)
    result = 1.0 / n[z.ds.launch]
    require(np.isclose(result.sum(), len(z.ds.active)), "Unequal token weights")
    return result


def losses(z, values, subset):
    w = target_weight(z)[subset]
    q = values[:, subset].copy()
    require(np.isfinite(q).all() and w.sum() > 0, "Unknown forecast")
    q[1:] = np.clip(q[1:], 1e-5, 1.0 - 1e-5)
    return np.average((q - z.target[:, subset]) ** 2, axis=1, weights=w)


def proof(z, phase, name, history):
    return {
        "protocol": matrix.PIN,
        "features": digest(matrix.MANIFEST),
        "algorithm": digest(train.__file__),
        "name": name,
        "config": config(name),
        "view": plan.ARMS[name][0],
        "stride": 4 if phase == "screen" else 1,
        "phase": phase,
        "n": int(dev(z).sum()) if phase != "full" else len(z.j),
        "history": history,
        "execution_allowed": False,
    }


def restore(z, phase, name):
    base = HOME / phase / name
    info = read(base / "receipt.json")
    stamp = info.pop("predictions")
    history = info["history"]
    require(
        stamp == digest(base / "predictions.npz")
        and info == proof(z, phase, name, history),
        "Prediction evidence changed",
    )
    with np.load(base / "predictions.npz", allow_pickle=False) as f:
        q = f["pred"]
    mask = dev(z) if phase != "full" else np.ones(len(z.j), dtype=bool)
    require(
        q.shape == z.target.shape
        and np.isnan(q[:, ~mask]).all()
        and np.isfinite(q[:, mask]).all(),
        "Scope",
    )
    check = []
    for cut, ix, test, take, _ in ds.folds(z, info["stride"]):
        take = take[mask[take]]
        if not len(take):
            continue
        test = np.unique(z.lookup[take])
        check.append(
            [
                cut,
                int(z.ready[ix].max()),
                len(ix),
                len(test),
                len(take),
                hashlib.sha256(test.astype("<i8").tobytes()).hexdigest(),
            ]
        )
    require(history == check and all(r[1] <= r[0] for r in check), "Folds changed")
    return q


def walk(z, phase, name):
    require(phase in ("screen", "refine", "full") and name in plan.ARMS, "Experiment")
    if phase != "screen":
        require(name in read(SHORTLIST)["refit"], "Cannot evaluate an unregistered arm")
    if phase == "full":
        require(
            read(HOME / "candidate.json")["proofs"][name]
            == digest(HOME / "refine" / name / "receipt.json"),
            "Selection not locked",
        )
    output = HOME / phase / name
    start = time.monotonic()
    if not (output / "receipt.json").exists():
        view = matrix.project(z, plan.ARMS[name][0])
        print("starting", phase, name, view.shape, flush=True)
        q, history = train.walk(
            z,
            config(name),
            stride=4 if phase == "screen" else 1,
            screen=phase != "full",
            label=name,
        )
        stream = io.BytesIO()
        np.savez_compressed(stream, pred=q)
        manifest = proof(z, phase, name, history)
        manifest["predictions"] = c.once(output / "predictions.npz", stream.getvalue())
        c.once(output / "receipt.json", encode(manifest, pretty=True))
    q = restore(z, phase, name)
    if phase == "full":
        earlier = restore(z, "refine", name)
        require(
            np.allclose(earlier[:, dev(z)], q[:, dev(z)], rtol=0, atol=1e-12),
            "Development did not replicate",
        )
    print(
        "verified",
        name,
        "sec",
        round(time.monotonic() - start, 1),
        "dev",
        losses(z, q, eligible_dev(z)).round(7).tolist(),
        flush=True,
    )
    return q


def shortlist(z):
    ref = reference(z)
    baseline = losses(z, ref, eligible_dev(z))
    stats = {}
    for name in plan.ARMS:
        q = restore(z, "screen", name)
        loss = losses(z, q, eligible_dev(z))
        stats[name] = {
            "mse": loss.tolist(),
            "mean_ratio": float((loss / baseline).mean()),
            "predictions": digest(HOME / "screen" / name / "receipt.json"),
        }
        print(
            name,
            round(stats[name]["mean_ratio"], 6),
            (100 * (1 - loss / baseline)).round(3).tolist(),
        )
    eligible = set(plan.ARMS) - {"eager", "control"}
    best = sorted(eligible, key=lambda a: (stats[a]["mean_ratio"], a))[:2]
    special = min(
        eligible - set(best),
        key=lambda a: (
            np.mean(np.array(stats[a]["mse"])[[2, 4, 5]] / baseline[[2, 4, 5]]),
            a,
        ),
    )
    result = {
        "protocol": matrix.PIN,
        "features": digest(matrix.MANIFEST),
        "period": "before 2026-12-01 UTC",
        "v3": baseline.tolist(),
        "labels": LABELS,
        "screen": stats,
        "refit": [*best, special, "control"],
        "selectable": [*best, special],
        "reason": "Top two eligible mean loss ratios, plus the best remaining mean of nominal20, net positive and robust20. Base arm is the ablation.",
        "execution_allowed": False,
    }
    print(c.once(SHORTLIST, encode(result, pretty=True)), result["refit"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["screen", "shortlist", "refine", "full"])
    parser.add_argument("arms", nargs="*")
    args = parser.parse_args()
    z = matrix.load()
    if args.phase == "shortlist":
        shortlist(z)
        return
    for name in args.arms:
        walk(z, args.phase, name)


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    with threadpool_limits(limits=1):
        main()
