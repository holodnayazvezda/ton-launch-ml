"""Paired re-fit with only certified pre-entry withdrawals resolved. No deployment."""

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
from tonml.core import digest, encode, read, require

from . import audit, choose, fit, matrix, plan, portable
from .sources import HOME, check_write

OUT = HOME / "fee15"
RULE = "2cc42eb1da22450322871a419e6ddee12db761d6c2ed949256d808e97e663a2f"
EDITS = "807743f74a3fb1c36fbd64917ef9d90471659885263d339818adcf11c0d6439d"
ARMS = ("genesis", "returns")
LOCK = OUT / "freeze.json"
REPORT = OUT / "refit.json"


def freeze():
    _, descriptor, _, version = portable.configuration()
    spec = read(OUT / "edits.json", EDITS)
    require(
        spec["rule"] == RULE and not read(OUT / "protocol.json", RULE)["promotion"],
        "Study not recognized",
    )
    details = {
        "time_ns": read(LOCK)["time_ns"] if LOCK.exists() else time.time_ns(),
        "protocol": RULE,
        "edits": EDITS,
        "implementation": digest(__file__),
        "version": version,
        "baseline": digest(audit.SCORES),
        "trainer": digest(train.__file__),
        "methods": descriptor["methods"],
        "arms": {s: fit.config(s) for s in ARMS},
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(LOCK, encode(details, pretty=True))


def revise(z):
    edits = read(OUT / "edits.json", EDITS)["edits"]
    require(
        len(edits) == 128
        and len({(i, j) for i, j, *_ in edits}) == 128
        and len({i for i, *_ in edits}) == 32,
        "Unrecognized profile count",
    )
    q = copy.copy(z)
    q.Y = z.Y.copy()
    q.status = z.status.copy()
    for i, j, state, lo, hi in edits:
        amount = int(ds.SIZES[j])
        require(
            z.complete[i]
            and z.status[i, j] == 1
            and state in ("strict", "miss", "bounded")
            and z.events[i, j] != 1
            and (state == "miss") == bool(z.Y[i, 3, j])
            and z.Y[i, 1, j] == 1
            and z.Y[i, 4, j] == 0
            and lo <= hi,
            "Unknown status or tie mismatch",
        )
        net = c.stressed(amount, state, lo)
        q.Y[i, 0, j] = min(net / amount, 1.0)
        q.Y[i, 1, j] = int(5 * net <= -amount)
        q.Y[i, 4, j] = int(net > 0)
        q.status[i, j] = 0 if state == "miss" else 2
    q.target = q.Y[z.lookup, :, z.j].T
    changed = np.any(q.target != z.target, axis=0)
    require(
        changed.sum() == 128
        and np.array_equal(q.target[[2, 3, 5]], z.target[[2, 3, 5]])
        and np.sum(q.status == 1) == 606,
        "Unintended effects on nominal events",
    )
    return q


def walk(name, pin):
    z = matrix.load()
    revised = revise(z)
    matrix.project(revised, plan.ARMS[name][0])
    path = OUT / (name + ".npz")
    receipt = OUT / (name + ".json")
    if not receipt.exists():
        pred, hist = train.walk(revised, fit.config(name), label="fee15_" + name)
        require(
            len(hist) == 154
            and hist == read(HOME / "full" / name / "receipt.json")["history"],
            "Calendar drift",
        )
        buf = io.BytesIO()
        np.savez_compressed(buf, pred=pred)
        check_write(
            receipt,
            encode(
                {
                    "freeze": pin,
                    "model": name,
                    "calendar": hist,
                    "data": check_write(path, buf.getvalue()),
                    "execution_allowed": False,
                },
                pretty=True,
            ),
        )
    print("verified", name, digest(path))


def load(z, name, pin):
    file = OUT / (name + ".npz")
    doc = read(OUT / (name + ".json"))
    require(
        doc["model"] == name
        and doc["freeze"] == pin
        and doc["data"] == digest(file)
        and doc["calendar"] == read(HOME / "full" / name / "receipt.json")["history"],
        "Wrong fit results",
    )
    with np.load(file, allow_pickle=False) as store:
        p = store["pred"]
    require(
        p.shape == z.target.shape and np.isfinite(p).all(), "Wrong prediction shape"
    )
    return p


def scores(pin):
    z = matrix.load()
    q = revise(z)
    old = {s: fit.restore(z, "full", s) for s in ARMS}
    new = {s: load(z, s, pin) for s in ARMS}
    methods = read(LOCK, pin)["methods"]
    with np.load(audit.SCORES, allow_pickle=False) as f:
        base = f["reference"]
        prev = f["proposed"]
        chosen = f["selected"]
    require(
        np.array_equal(choose.blend(z, base, old, methods), prev),
        "Historical blended result",
    )
    nxt = choose.blend(q, base, new, methods)
    view = metrics.Audit(z.ds)
    stats = {}
    for i, label in enumerate(fit.LABELS):
        a, b = prev[i], nxt[i]
        y = q.target[i]
        stats[label] = view.compare((b - y) ** 2, (a - y) ** 2)
        if i:
            stats[label]["cross_entropy"] = [
                float(view.by_launch(metrics.cross_entropy(p, y.astype(bool))).mean())
                for p in (a, b)
            ]
    groups = {
        "all": np.ones(len(z.j), bool),
        "december": ~fit.dev(z),
        "fee300": z.extra["fee"][z.lookup] == 300,
    }
    months = z.ds.moment[z.ds.launch].astype("datetime64[s]").astype("datetime64[M]")
    groups.update({str(m): months == m for m in np.unique(months)})
    details = {
        k: {
            "former": audit.section(z, base, prev, mask),
            "same_estimates": audit.section(q, base, prev, mask),
            "updated": audit.section(q, base, nxt, mask),
            "paired": audit.section(q, prev, nxt, mask),
        }
        for k, mask in groups.items()
    }
    changed = np.any(z.target != q.target, axis=0)
    return {
        "freeze": pin,
        "rule": RULE,
        "edits": EDITS,
        "code": digest(__file__),
        "n_changed_profiles": int(changed.sum()),
        "n_changed_launches": int(np.unique(z.ds.launch[changed]).size),
        "unknown_before": int((z.status == 1).sum()),
        "unknown_after": int((q.status == 1).sum()),
        "affected_watch": int(changed[chosen].sum()),
        "watch_n": len(chosen),
        "target_change": {
            label: float((q.target[i] - z.target[i]).sum())
            for i, label in enumerate(fit.LABELS)
        },
        "tests": stats,
        "samples": details,
        "execution_allowed": False,
        "promotion": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["lock", "compare", "walk", *ARMS])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        p = freeze()
        if args.cmd == "lock":
            revise(matrix.load())
            print(p)
            return
        if args.cmd in ARMS:
            walk(args.cmd, p)
            return
        if args.cmd == "walk":
            for name in ARMS:
                walk(name, p)
        result = scores(p)
        print(check_write(REPORT, encode(result, pretty=True)))
        for k in ("all", "december", "fee300"):
            print(
                k,
                {
                    h: round(v["reduction_pct"], 4)
                    for h, v in result["samples"][k]["paired"]["heads"].items()
                },
            )


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    main()
