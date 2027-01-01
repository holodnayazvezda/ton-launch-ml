"""Paired launch-level comparisons for demand and the original 24 labels."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, require

from . import demand_model as m
from . import partition
from .sources import check_write

FIT = "97caeaa94a898b7c217102d56003dff64e8e3b1001249f81e6c2d3684d12537b"


def avg(x):
    return float(np.mean(x)) if len(x) else None


class Compare:
    def __init__(self, rows, bootstrap, known):
        self.days = np.array([r["day"] for r in rows])
        self.known = np.array([r["g"] in known for r in rows], bool)
        self.groups, self.index, self.counts = np.unique(
            [r["g"] for r in rows], return_inverse=True, return_counts=True
        )
        self.weights = None
        n = len(self.groups)
        if n > 1 and bootstrap:
            rng = np.random.default_rng(81425)
            w = rng.multinomial(n, [1 / n] * n, 4000).astype(float)
            self.weights = w / (w @ self.counts)[:, None]

    def compare(self, model, base):
        d = model - base
        require(
            model.shape == base.shape == self.days.shape and np.isfinite(d).all(),
            "Wrong unit of analysis",
        )
        ci = None
        if self.weights is not None:
            vals = np.bincount(self.index, weights=d)
            ci = np.quantile(self.weights @ vals, [0.025, 0.975]).tolist()
        return {
            "n": len(d),
            "creators": len(self.groups),
            "model": avg(model),
            "reference": avg(base),
            "delta": avg(d),
            "reduction_pct": 100 * (1 - avg(model) / avg(base))
            if len(d) and avg(base) > 0
            else None,
            "ci95": ci,
            "omit_day": {
                str(k): avg(d[self.days != k]) for k in sorted(set(self.days))
            },
            "prior_creator_n": int(self.known.sum()),
            "prior_creator_delta": avg(d[self.known]),
            "unseen_creator_delta": avg(d[~self.known]),
        }


def group(rows, y, p, mask):
    chosen = [r for r, o in zip(rows, mask, strict=True) if o]
    valid = [r for r in chosen if r["net"] is not None]
    known = [r for r in valid if not r["grid"][2][3]]
    return {
        "n": len(chosen),
        "creators": len({r["g"] for r in chosen}),
        "forecast": avg(p[mask]),
        "hits": int(y[mask].sum()),
        "rate": avg(y[mask]),
        "simulated": len(valid),
        "unknown": len(valid) - len(known),
        "simulated_positive": sum(r["net"] > 0 for r in valid),
        "simulated_mean_ton": avg([r["net"] / 1e9 for r in valid]),
        "known_mean_ton": avg([r["net"] / 1e9 for r in known]),
    }


def precision(y, p):
    # Average precision using all observations at the same score as one block.
    if not y.sum():
        return None
    order = np.argsort(-p, kind="stable")
    last = np.r_[p[order][1:] != p[order][:-1], True]
    positives = np.cumsum(y[order])[last]
    hits = np.diff(np.r_[0, positives])
    return float((hits * positives / (np.flatnonzero(last) + 1)).sum() / y.sum())


def compare(data, model, rows, pred, *, historical):
    require(len(rows) == len(pred), "Coverage")
    flow_ok = [i for i, r in enumerate(rows) if r["flow"] is not None]
    selected = [rows[i] for i in flow_ok]
    observation = np.array([r["flow"] for r in selected], float).reshape(-1, 3)
    known = {q["g"] for q in data["recent"]}
    all_known = {q["g"] for s in ("recent", "early", "old") for q in data[s]}
    c = Compare(selected, historical, known)
    n = len(rows)
    out = {
        "n": n,
        "flow_n": len(selected),
        "known_any": sum(r["g"] in all_known for r in rows),
        "days": sorted({r["day"] for r in rows}),
        "scores": {},
    }
    if not n:
        return out
    grid_valid = [i for i, v in enumerate(rows) if None not in v["grid"]]
    grid_obs = np.array([rows[i]["grid"] for i in grid_valid], float).reshape(-1, 4, 6)
    d = Compare([rows[i] for i in grid_valid], historical, known)

    def errors(arm):
        p = np.array(
            [
                [
                    [pred[i][arm]["grid"][str(k)][f] for f in partition.FIELDS]
                    for k in partition.SIZES
                ]
                for i in grid_valid
            ],
            float,
        ).reshape(-1, 4, 6)
        return (grid_obs - p) ** 2

    recent = errors("recent")
    for arm, a in model["arms"].items():
        e = errors(arm)
        ans = {
            "grid": d.compare(e.mean((1, 2)), recent.mean((1, 2))),
            "grid_by_label": {
                f: d.compare(e[:, :, j].mean(1), recent[:, :, j].mean(1))
                for j, f in enumerate(partition.FIELDS)
            },
            "flow": {},
        }
        for j, k in enumerate(m.study()["targets"]):
            s = a["flow"][k]
            p = np.array([pred[i][arm]["flow"][k] for i in flow_ok], float)
            y = observation[:, j]
            control = np.array([pred[i]["recent"]["flow"][k] for i in flow_ok], float)
            brier = (p - y) ** 2
            q = s["q90"]
            high = p >= q
            ans["flow"][k] = {
                "constant": s["constant"],
                "predicted": avg(p),
                "prevalence": avg(y),
                "hits": int(y.sum()),
                "logloss": avg(-y * np.log(p) - (1 - y) * np.log1p(-p)),
                "average_precision": precision(y, p),
                "vs_constant": c.compare(brier, (s["constant"] - y) ** 2),
                "vs_recent": c.compare(brier, (control - y) ** 2),
                "train_q90": q,
                "upper": group(selected, y, p, high),
                "rest": group(selected, y, p, ~high),
            }
        out["scores"][arm] = ans
    return out


def evaluate(which, refit):
    model = m.load(FIT)
    historic = which == "record"
    src = m.sample()
    rows = src.pop("late")
    if refit:
        require(m.freeze(model["time_ns"]) == model, "Fit changed")
    if historic:
        expected = model["forecast"]
        sha = m.SAMPLE
        destination = m.OUT / "report.json"
    else:
        folder = m.OUT / ("post" if which == "future" else "smoke")
        path = folder / "rows.json.gz"
        body = json.loads(gzip.decompress(path.read_bytes()))
        require(
            body["fit"] == FIT
            and body["sample"] == which
            and (which == "smoke" or body["slots"] == m.study()["future"]["slots"]),
            "Different forward cohort",
        )
        rows = body["rows"]
        expected = body["forecast"]
        sha = digest(path)
        destination = (
            (m.OUT / "future.json") if which == "future" else folder / "report.json"
        )
    pred = [{k: m.forecast(a, r["x"]) for k, a in model["arms"].items()} for r in rows]
    require(sha256(encode(pred)).hexdigest() == expected, "Changed prediction")
    with threadpool_limits(limits=1):
        results = compare(src, model, rows, pred, historical=historic)
    doc = {
        "fit": FIT,
        "inputs": sha,
        "sample": which,
        "code": digest(__file__),
        "forecast": expected,
        "metrics": results,
        "execution_allowed": False,
        "promotion": False,
    }
    return destination, doc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=["record", "future", "smoke"])
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    file, report = evaluate(args.sample, args.refit)
    b = encode(report, pretty=True)
    if args.verify:
        require(file.read_bytes() == b, "Report drift")
        print("verified", digest(file))
    else:
        print(check_write(file, b))
    for k, s in report["metrics"]["scores"].items():
        ext = s["flow"]["external"]
        print(
            k,
            ext["vs_constant"]["model"],
            ext["vs_constant"]["reduction_pct"],
            ext["vs_recent"]["reduction_pct"],
            s["grid"]["reduction_pct"],
        )


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    main()
