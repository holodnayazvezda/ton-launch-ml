"""Chronological conditional-event calibration of strictly positive economic payout."""

from __future__ import annotations

import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import economics, metrics
from tonml.core import digest, encode, read, require

from . import cash, net_train, pins
from . import dataset as ds


def posterior(z, cut):
    prior = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], (4, 1))
    prior[:, 4] = 1.0 - economics.ADDITIONAL / (ds.SIZES * 0.20)
    keep = (z.ready[:, None] <= cut) & (z.events >= 0)
    _, size = np.where(keep)
    ids = 7 * size + z.events[keep]
    counts = np.bincount(ids, minlength=28).reshape(4, 7)
    hits = np.bincount(ids, weights=z.Y[:, 4, :][keep], minlength=28).reshape(4, 7)
    latest = int(z.ready[keep.any(1)].max(initial=0))
    require(latest <= cut and np.all(hits <= counts), "Future posterior")
    return (hits + 12 * prior) / (counts + 12), latest, counts, hits


def walk(z):
    d = z.ds
    pred = np.full(len(d.y), np.nan)
    folds = []
    worst = 0.0
    for cut in np.unique(d.rowcut):
        table, last, counts, _ = posterior(z, int(cut))
        test = d.rowcut == cut
        require(
            last <= cut < d.ready[test].min() and not np.isfinite(pred[test]).any(),
            "Overlap",
        )
        pred[test] = np.sum(table[d.stake[test]] * d.v[test], axis=1)
        py = np.array(
            [
                cash.predict(table[j], v)
                for j, v in zip(d.stake[test], d.v[test], strict=True)
            ]
        )
        worst = max(worst, float(abs(py - pred[test]).max()))
        folds.append([int(cut), last, int(counts.sum()), int(test.sum())])
    require(
        worst < 1e-10 and np.isfinite(pred).all() and len(folds) == 154,
        "Invalid scoring",
    )
    return pred, folds, worst


def check_scores(z, p):
    from .evidence import NET_AUDIT

    d = z.ds
    base = d.v[:, 4:].sum(1)
    y = d.pnl > 0
    audit = metrics.Audit(d)
    gate = audit.compare((p - y) ** 2, (base - y) ** 2)
    rows, _, _ = net_train.score(z, y, {"candidate": p, "control": base})
    rows = {"net": rows["candidate"], "nominal": rows["control"]}
    existing = read(net_train.net.ROOT / "audit.json", NET_AUDIT)
    for name in ("constant", "control", "candidate"):
        rows[name] = existing["scores"][name]
    require(
        abs(
            rows["nominal"]["groups"]["all"]["brier"]
            - existing["scores"]["nominal"]["groups"]["all"]["brier"]
        )
        < 1e-10,
        "Not the same forecasts",
    )
    gate_pass = bool(
        gate["passed"]
        and rows["net"]["groups"]["all"]["log_loss"]
        <= rows["nominal"]["groups"]["all"]["log_loss"]
    )
    return rows, gate, gate_pass


def run(*, verify=False):
    plan = read(cash.ROOT / "plan.json", cash.PLAN)
    require(
        plan["parent"] == pins.BUNDLE and not plan["execution_allowed"],
        "Incorrect net task",
    )
    with threadpool_limits(limits=1):
        z = ds.load()
        p, folds, worst = walk(z)
        scores, gate, passed = check_scores(z, p)
        table, last, counts, hits = posterior(z, c.END)
        lookup = {str(v): n for n, v in enumerate(z.ds.key)}
        examples = []
        from .evidence import CASES

        for row in read(ds.ROOT / "audit/cases.json", CASES)["cases"]:
            r = z.ds.launch == lookup[row["token"]]
            examples.append(
                {
                    "token": row["token"],
                    "estimates": {
                        str(ds.SIZES[j]): float(x)
                        for j, x in zip(z.j[r], p[r], strict=True)
                    },
                }
            )
    path = cash.ROOT / "model.json"
    issued = read(path)["issued_ns"] if path.exists() else time.time_ns()
    model = {
        "schema": "ton-v3-cash-table-1",
        "parent": pins.BUNDLE,
        "protocol": cash.PLAN,
        "cutoff": c.END,
        "latest": last,
        "table": table.tolist(),
        "passed": passed,
        "issued_ns": issued,
        "execution_allowed": False,
    }
    if not verify:
        print(c.once(path, encode(model, pretty=True)))
    audit = {
        "scores": scores,
        "paired": gate,
        "passed": passed,
        "parent": pins.BUNDLE,
        "model": digest(path),
        "max_scalar_diff": worst,
        "folds": folds,
        "cases": examples,
        "counts": counts.tolist(),
        "positives": hits.astype(int).tolist(),
        "execution_allowed": False,
    }
    if verify:
        from .evidence import CASH_AUDIT

        ref = cash.load()
        saved = read(cash.ROOT / "audit.json", CASH_AUDIT)
        require(
            ref == model
            and saved["folds"] == folds
            and saved["passed"] == passed
            and all(
                abs(x - y) <= 1e-12
                for r, s in zip(examples, saved["cases"], strict=True)
                for x, y in zip(
                    r["estimates"].values(),
                    [s["estimates"][k] for k in r["estimates"]],
                    strict=True,
                )
            ),
            "Rebuilt cash table drift",
        )
        for k, r in scores.items():
            for section, group in r["groups"].items():
                require(
                    abs(group["brier"] - saved["scores"][k]["groups"][section]["brier"])
                    < 1e-10,
                    "Wrong loss",
                )
        return {
            "ok": True,
            "mode": "cash",
            "cuts": len(folds),
            "values": len(p),
            "max_abs_diff": worst,
            "execution_allowed": False,
        }
    print(c.once(cash.ROOT / "audit.json", encode(audit, pretty=True)))
    print(passed, worst, gate)
    for k, item in scores.items():
        print(
            k, item["groups"]["all"], item["ap"], item["groups"]["v2_selected"]["brier"]
        )


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    run()
