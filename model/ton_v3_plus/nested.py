"""Estimate selection sensitivity without choosing parameters on a scored month."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import itertools
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import economics, metrics
from ton_v3 import dataset as ds
from ton_v3 import evaluate, train
from tonml.core import digest, encode, iso, read, require

from . import audit, calibrate, choose, fit, matrix, plan, validation_design
from .validation_design import POOL, ROOT

PIN = "af066909cef34a37a647b7481c1cb054e0240a98c8254925d09de7f46a373786"


def full(z, name):
    if name in read(fit.SHORTLIST)["selectable"]:
        return fit.restore(z, "full", name)
    path = ROOT / name
    doc = read(path / "receipt.json")
    require(
        doc["design"] == PIN
        and doc["matrix"] == digest(matrix.MANIFEST)
        and doc["config"] == fit.config(name)
        and digest(path / "pred.npz") == doc["hash"],
        "Auxiliary fits changed",
    )
    with np.load(path / "pred.npz", allow_pickle=False) as f:
        q = f["pred"]
    require(q.shape == z.target.shape and np.isfinite(q).all(), "Missing predictions")
    for log, (cut, rows, test, take, _) in zip(doc["folds"], ds.folds(z), strict=True):
        require(
            log
            == [
                cut,
                int(z.ready[rows].max()),
                len(rows),
                len(test),
                len(take),
                hashlib.sha256(test.astype("<i8").tobytes()).hexdigest(),
            ]
            and log[1] <= cut,
            "Invalid nested fold",
        )
    return q


def replay_arm(z, name):
    require(
        name in POOL and name not in read(fit.SHORTLIST)["refit"],
        "Wrong additional arm",
    )
    path = ROOT / name
    if not (path / "receipt.json").exists():
        matrix.project(z, plan.ARMS[name][0])
        q, log = train.walk(z, fit.config(name), label="nested " + name)
        buf = io.BytesIO()
        np.savez_compressed(buf, pred=q)
        info = {
            "design": PIN,
            "config": fit.config(name),
            "folds": log,
            "matrix": digest(matrix.MANIFEST),
            "hash": c.once(path / "pred.npz", buf.getvalue()),
            "execution_allowed": False,
        }
        c.once(path / "receipt.json", encode(info, pretty=True))
    full(z, name)
    print("verified", name, flush=True)


def options(z, ref, screen, full_set, past):
    base = fit.losses(z, ref, past)
    summary = {k: fit.losses(z, q, past) / base for k, q in screen.items()}
    ranked = sorted(POOL, key=lambda k: (summary[k].mean(), k))
    special = min(ranked[2:], key=lambda k: (summary[k][[2, 4, 5]].mean(), k))
    short = ranked[:2] + [special]
    variants = sorted(short + list(calibrate.NAMES))
    v = ref[:, past]
    y = z.target[:, past]
    cost = economics.COST / ds.SIZES[z.j[past]]
    weight = fit.target_weight(z)[past]
    grid = []
    for n in (1, 2):
        for names in itertools.combinations(variants, n):
            forecast = sum(full_set[k][:, past] for k in names) / n
            for b in choose.BLENDS:
                pred = np.array(
                    [
                        choose.bound(forecast[i], v[i], i, b, cost)
                        for i in range(len(base))
                    ]
                )
                losses = np.average((pred - y) ** 2, axis=1, weights=weight)
                grid.append((names, b, losses))
    winners = []
    for budget in (0, 1, 2):
        for pair in itertools.combinations(sorted(short), budget):
            allowed = set(pair) | set(calibrate.NAMES)
            heads = {}
            score = 0.0
            for i, name in enumerate(fit.LABELS):
                single = [(base[i], 0.0, ())]
                single.extend(
                    (t[i], beta, names)
                    for names, beta, t in grid
                    if set(names) <= allowed
                )
                best, w, group = min(single)
                heads[name] = {"weight": w, "members": list(group)}
                score += best / base[i]
            winners.append((score, budget, pair, heads))
    _, _, trees, methods = min(winners)
    return {"finalists": short, "trees": list(trees), "methods": methods}


def rolling(z, base):
    screen = {k: fit.restore(z, "screen", k) for k in POOL}
    preds = {k: full(z, k) for k in POOL}
    adj, _, _ = calibrate.walk(z, base)
    preds.update(adj)
    d = z.ds
    month = np.asarray([iso(t)[:7] for t in d.moment[d.launch]])
    out = base.copy()
    recap = {}
    for label in sorted(set(month)):
        test = month == label
        cut = int(d.rowcut[test].min())
        prev = d.ready <= cut
        require(
            not (test & prev).any() and not (prev & ~fit.dev(z)).any(), "Nested leakage"
        )
        n = len(np.unique(d.launch[prev]))
        doc = {
            "cut": iso(cut),
            "mature_launches": n,
            "n": len(np.unique(d.launch[test])),
            "last_maturity": iso(int(d.ready[prev].max())) if prev.any() else None,
        }
        if n >= 500:
            doc.update(options(z, base, screen, preds, prev))
            out[:, test] = choose.blend(z, base, preds, doc["methods"])[:, test]
        recap[label] = doc
        print(label, n, doc.get("trees", []), flush=True)
    return out, recap


def ranking(z, view, scores, denominator):
    d = z.ds
    panel = view.grid(scores[2], -np.inf)
    j = panel.argmax(1)
    row = view.map[np.arange(view.N), j]
    confidence = panel.max(1)
    picks = []
    count = 0
    history = d.moment + c.m.READY
    for cut in np.unique(d.rowcut):
        past = d.active[history[d.active] <= cut]
        if len(past) < 500:
            continue
        today = d.active[d.cutoff[d.active] == cut]
        count += len(today)
        kth = len(past) - (len(past) + denominator - 1) // denominator
        threshold = np.partition(confidence[past], kth)[kth]
        indices = row[today[confidence[today] >= threshold]]
        require((indices >= 0).all(), "Invalid top stake")
        picks.extend(indices)
    ix = np.asarray(picks, dtype=int)
    require(count == 7072 and (ix >= 0).all(), "Eligibility changed")
    return {
        **evaluate.group_report(z, ix, *scores[:2]),
        "eligible": count,
        "fee_300": int((z.extra["fee"][z.lookup[ix]] == 300).sum()),
        "p20_mean": float(scores[2, ix].mean()) if len(ix) else None,
        "dec_picks": int((~fit.dev(z)[ix]).sum()),
        "dec_hits": int((z.target[2, ix] * ~fit.dev(z)[ix]).sum()),
    }


def run(z):
    base = fit.reference(z)
    view = metrics.Audit(z.ds)
    proposed, log = rolling(z, base)
    revised = copy.copy(z)
    revised.old = base
    proof = read(audit.REPORT)
    require(proof["oof"] == digest(audit.SCORES), "Changed score")
    with np.load(audit.SCORES, allow_pickle=False) as f:
        arms = {
            "v3": base,
            "raw": f["proposed"],
            "plus": f["promoted"],
            "nested": proposed,
        }
    reports = {
        name: evaluate.assess(revised, view, i, proposed[i])
        for i, name in enumerate(fit.LABELS)
    }
    policy, picks = audit.signals(z, view, proposed)
    result = {
        "scope": "Retrospective selection sensitivity only. Secondary, no promotion.",
        "design": PIN,
        "policy": policy,
        "scores": reports,
        "calendar": log,
        "ranking": {
            name: {str(k): ranking(z, view, est, k) for k in (100, 20)}
            for name, est in arms.items()
        },
        "gates": audit.allowed(proof["policy"]["baseline"], policy),
        "execution_allowed": False,
        "trading_signal": False,
    }
    buf = io.BytesIO()
    np.savez_compressed(buf, proposed=proposed, picks=picks)
    result["hash"] = c.once(ROOT / "scores.npz", buf.getvalue())
    print(c.once(ROOT / "report.json", encode(result, pretty=True)))
    print(
        "relative pct",
        [round(reports[k]["groups"]["all"]["reduction_pct"], 4) for k in fit.LABELS],
    )
    print(
        "picks", len(picks), policy["positive"], policy["nominal20"], policy["loss20"]
    )


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=POOL)
    args = parser.parse_args()
    require(validation_design.lock() == PIN, "Design changed")
    with threadpool_limits(limits=1):
        z = matrix.load()
        if args.arm:
            replay_arm(z, args.arm)
        else:
            run(z)
