"""Paired label-only ablation. Never alter the official outcomes or the split matrix."""

from __future__ import annotations

import argparse
import copy
import io
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import metrics
from ton_v3 import dataset as ds
from ton_v3 import train
from tonml.core import ROOT, digest, encode, read, require

from . import audit, choose, fit, matrix, plan, portable
from .sources import HOME, check_write

OUT = HOME / "migration"
ROWS = OUT / "edits.json"
DESIGN = OUT / "plan.json"
RESULT = OUT / "refit.json"
BASE = "4003ba6d619d35f53d9492e6529eb30a2ea55ddf6525766dd37d63e48ab84095"
STUDY = ROOT / "research/ton_v3_plus_migration/ablation/results.json"
ARMS = ("genesis", "returns")


def derive():
    from research.ton_v3_plus_migration.ablation import evaluate as check

    z = matrix.load()
    summary, rows = check.run()
    original = read(STUDY, BASE)
    require(
        summary == original["summary"]
        and original["predictions"] == digest(audit.SCORES),
        "External report",
    )
    patches = []
    for token, row in rows.items():
        if row.get("sensitivity_only"):
            continue
        (i,) = np.nonzero(z.key == token)[0].tolist()
        for size, v in row["profiles"].items():
            if v["status"] == "unknown":
                continue
            (j,) = np.nonzero(ds.SIZES == size)[0].tolist()
            patches.append([i, j, v["status"], v["low"], v["high"]])
    edits = sorted(patches)
    truth, edit, counts = check.change(check.load(), rows, "with_bounds")
    require(
        original["estimates"]["with_bounds"]["transitions"] == counts, "Different edits"
    )
    modified = update(z, edits)
    require(
        edit.sum() == 9 and np.array_equal(modified.target, truth),
        "Mismatched verification labels",
    )
    print(
        check_write(
            ROWS,
            encode(
                {
                    "source": BASE,
                    "rows": edits,
                    "target_counts": counts,
                    "execution_allowed": False,
                },
                pretty=True,
            ),
        )
    )
    print(lock())


def update(z, edits):
    revised = copy.copy(z)
    revised.Y = z.Y.copy()
    require(
        len(edits) == 13
        and len({(i, j) for i, j, *_ in edits}) == 13
        and len({i for i, *_ in edits}) == 4,
        "Edit count",
    )
    for i, j, status, lo, hi in edits:
        stake = int(ds.SIZES[j])
        require(
            z.complete[i]
            and z.status[i, j] == 1
            and z.events[i, j] == 1
            and 0 <= i < len(z.Y)
            and 0 <= j < 4
            and z.Y[i, 1, j] == 1
            and not z.Y[i, 2:, j].any()
            and lo <= hi
            and 5 * hi < stake,
            "Invalid old outcome",
        )
        net = c.stressed(stake, status, lo)
        revised.Y[i, :, j] = [
            min(1.0, net / stake),
            5 * net <= -stake,
            False,
            status == "miss",
            net > 0,
            False,
        ]
    revised.target = revised.Y[z.lookup, :, z.j].T
    require(np.sum((z.target != revised.target).any(0)) == 9, "Out-of-sample edits")
    return revised


def lock():
    cfg, descriptor, _, stamp = portable.configuration()
    edits = read(ROWS)
    require(
        edits["source"] == BASE
        and not edits["execution_allowed"]
        and not cfg["policy_change"]
        and sorted({v for r in descriptor["methods"].values() for v in r["members"]})
        == sorted(ARMS),
        "Configuration",
    )
    return check_write(
        DESIGN,
        encode(
            {
                "issued_ns": read(DESIGN)["issued_ns"]
                if DESIGN.exists()
                else time.time_ns(),
                "code": digest(__file__),
                "version": stamp,
                "edits": digest(ROWS),
                "old": digest(audit.SCORES),
                "algorithm": digest(train.__file__),
                "source": BASE,
                "arms": {s: fit.config(s) for s in ARMS},
                "methods": descriptor["methods"],
                "purpose": "Train again with only 13 simulator relabels from supply-based migration. Nine changed evaluation profiles. 8 price misses, 4 strict and 1 lower bound. Keep #109 at 2 TON unresolved. No separate unverified fee-claim assumption.",
                "fixed": "Same two V3+ ensembles, features, old context summaries, parent forecasts, seeds, 154 daily cuts and blending weights. Use only labels with t0+1025 <= cutoff. No search. Only the extra trees and the corresponding blended measurements change. Do not silently relearn the parent or rewrite prior actor histories.",
                "primary": "Paired positive Brier under corrected labels vs unchanged V3+ under those SAME corrected labels. Report log loss, weekly and creator intervals; ROI, risk, misses, gain, robust for raw diagnostic candidates only. Separate movement from changing the labels and from retraining. One vote per launch. Check all months, December and fee 3%.",
                "scope": "Historical sensitivity only. Four launches are insufficient for a new policy. No promotion or change to published decisions or future trials.",
                "promotion": False,
                "execution_allowed": False,
            },
            pretty=True,
        ),
    )


def load():
    stamp = lock()
    spec = read(DESIGN, stamp)
    z = matrix.load()
    q = update(z, read(ROWS, spec["edits"])["rows"])
    return z, q, stamp


def path(name):
    return OUT / (name + ".npz"), OUT / (name + ".json")


def walk(name):
    z, revised, pin = load()
    folder, meta = path(name)
    if not meta.exists():
        matrix.project(revised, plan.ARMS[name][0])
        t = time.monotonic()
        q, history = train.walk(revised, fit.config(name), label="supply_" + name)
        require(
            len(history) == 154
            and history == read(HOME / "full" / name / "receipt.json")["history"],
            "Calendar",
        )
        file = io.BytesIO()
        np.savez_compressed(file, pred=q)
        check_write(
            meta,
            encode(
                {
                    "plan": pin,
                    "name": name,
                    "calendar": history,
                    "data": check_write(folder, file.getvalue()),
                    "execution_allowed": False,
                },
                pretty=True,
            ),
        )
        print("Seconds", round(time.monotonic() - t, 1))
    output = restore(z, name, pin)
    print(
        "verified",
        name,
        digest(folder),
        fit.losses(revised, output, np.ones(len(revised.j), bool)),
    )


def restore(z, name, pin):
    folder, meta = path(name)
    reference = fit.restore(z, "full", name)
    doc = read(meta)
    require(
        doc["plan"] == pin
        and doc["name"] == name
        and digest(folder) == doc["data"]
        and doc["calendar"] == read(HOME / "full" / name / "receipt.json")["history"],
        "Invalid retrain",
    )
    with np.load(folder, allow_pickle=False) as g:
        y = g["pred"]
    require(y.shape == reference.shape and np.isfinite(y).all(), "Bad output")
    return y


def assess():
    z, revised, pin = load()
    doc = read(DESIGN, pin)
    original = {s: fit.restore(z, "full", s) for s in ARMS}
    corrected = {s: restore(z, s, pin) for s in ARMS}
    with np.load(audit.SCORES, allow_pickle=False) as file:
        base = file["reference"]
        old = file["proposed"]
        promoted = file["promoted"]
    require(
        np.array_equal(choose.blend(z, base, original, doc["methods"]), old)
        and np.array_equal(old[4], promoted[4]),
        "Different baseline",
    )
    new = choose.blend(revised, base, corrected, doc["methods"])
    scope = {
        "all": np.ones(len(z.j), bool),
        "december": ~fit.dev(z),
        "fee_300": z.extra["fee"][z.lookup] == 300,
    }
    months = z.ds.moment[z.ds.launch].astype("datetime64[s]").astype("datetime64[M]")
    for month in np.unique(months):
        scope[str(month)] = months == month
    report = {}
    for k, m in scope.items():
        # The same predictions are compared to two targets; only retrain_vs_static
        # holds the verified settlement labels fixed while changing predictions.
        report[k] = {
            "old_labels": audit.section(z, base, old, m),
            "corrected_labels": audit.section(revised, base, old, m),
            "retrain_vs_static": audit.section(revised, old, new, m),
        }
    view = metrics.Audit(z.ds)
    stats = {}
    for i, head in enumerate(fit.LABELS):
        truth = revised.target[i]
        a = (old[i] - truth) ** 2
        b = (new[i] - truth) ** 2
        scores = view.compare(b, a)
        if i:
            la = metrics.cross_entropy(old[i], truth.astype(bool))
            lb = metrics.cross_entropy(new[i], truth.astype(bool))
            scores["log_loss"] = {
                "static": float(view.by_launch(la).mean()),
                "refit": float(view.by_launch(lb).mean()),
            }
        stats[head] = scores
    return {
        "plan": pin,
        "edits": doc["edits"],
        "trials": {name: digest(path(name)[1]) for name in ARMS},
        "statistics": stats,
        "samples": report,
        "published_watch_change": False,
        "promotion": False,
        "execution_allowed": False,
    }


def compare():
    report = assess()
    print(check_write(RESULT, encode(report, pretty=True)))
    for k in ("all", "december", "fee_300"):
        rows = report["samples"][k]["retrain_vs_static"]["heads"]
        print(k, {h: round(v["reduction_pct"], 4) for h, v in rows.items()})


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("derive", "walk", "compare", *ARMS))
    cmd = p.parse_args().command
    with threadpool_limits(limits=1):
        if cmd == "derive":
            derive()
        elif cmd == "compare":
            compare()
        elif cmd == "walk":
            for arm in ARMS:
                walk(arm)
            compare()
        else:
            walk(cmd)
