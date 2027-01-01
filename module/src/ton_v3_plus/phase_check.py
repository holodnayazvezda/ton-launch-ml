"""A matched comparison of process-weighted and honest-forest payouts."""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import arrivals_fit, flow_fit, partition, payoff_check
from . import distribution_replay as e
from . import phase_design as d
from . import phase_fit as fit
from . import phase_math as f
from .sources import HOME, check_write

PIN = "53fc2bf3e91a9fff6875ff10b396580af5db6ca617e5b1ce33cd01095618b46f"
ARCHIVE = "3c7e830cef4a6807183df31175b75c45d8ddc7812a43fe1d6de651cbbcd4f78a"


def load():
    conf = read(d.FREEZE, PIN)
    plan = read(d.PLAN, fit.PLAN)
    require(
        conf["plan"] == fit.PLAN
        and conf["engine"] == digest(f.__file__)
        and conf["code"] == digest(fit.__file__)
        and plan["code"] == digest(d.__file__)
        and conf["time_ns"] < plan["future"]["start"] * 10**9,
        "Changed phase operator",
    )
    return conf


def compare(x, y, meta, bootstrap):
    out = e.comparison(x, y, meta, bootstrap)
    a = np.asarray([v[1] for v in meta])
    groups, g = np.unique(a, return_inverse=True)
    shift = (y - x).reshape(len(x), -1).mean(1)
    cost = np.bincount(g, weights=shift)
    keep = ~np.isin(g, np.argsort(cost, kind="stable")[:10])
    out.update(
        issuer_equal_delta=float(np.mean(cost / np.bincount(g))),
        drop_10_delta=float(np.mean(shift[keep])) if len(groups) > 10 else None,
    )
    return out


def evaluate(model, flow, weights, meta, states, events, archived):
    n = len(states)
    require(n == len(events) == len(meta) == len(flow), "Unmatched phases")
    if n == 0:
        return {"n": 0, "scores": None}
    classes = np.asarray(events)
    usable = np.flatnonzero(classes >= 0)
    require(np.isin(classes, [-1, 0, 1, 2, 3, 4]).all(), "Unknown event")
    summary = {
        "n": n,
        "flow_known": len(usable),
        "event_counts": np.bincount(classes[usable], minlength=5).tolist(),
        "predicted": flow.mean(axis=0).tolist(),
        "brier_state": {},
        "scores": {},
    }
    if usable.size:
        loss = np.square(flow[usable] - np.eye(5)[classes[usable], None, :]).sum(2)
        for k, name in enumerate(d.ARMS[:3]):
            summary["brier_state"][name] = compare(
                loss[:, 0], loss[:, k], [meta[i] for i in usable], archived
            )
    answers = np.asarray(states, np.int64)
    train = np.asarray(model["states"], np.int64)
    y = answers[:, :, 0] / np.asarray(partition.SIZES)
    hits = {}
    for i, arm in enumerate(d.ARMS):
        rec = {
            name: np.zeros((n, 4))
            for name in (
                "crps",
                "crps_positive",
                "mse",
                "positive",
                "risk",
                "covered",
                "width",
                "mean",
            )
        }
        for j, size in enumerate(partition.SIZES):
            w = weights[j][i]
            require(
                w.shape == (n, len(train))
                and np.all(w >= 0)
                and np.all(np.abs(w.sum(1) - 1) < 1.0e-10),
                "Missing tilted mass",
            )
            values = train[:, j, 0] / size
            outcome = y[:, j]
            rec["crps"][:, j] = e.crps(values, w, outcome)
            rec["crps_positive"][:, j] = e.crps(
                np.maximum(0, values), w, np.maximum(0, outcome)
            )
            rec["mean"][:, j] = w @ values
            rec["mse"][:, j] = (rec["mean"][:, j] - outcome) ** 2
            rec["positive"][:, j] = (w @ (values > 0) - (outcome > 0)) ** 2
            rec["risk"][:, j] = (w @ (values <= -0.20) - (outcome <= -0.20)) ** 2
            order = np.asarray(model["order"][j])
            cdf = np.cumsum(w[:, order], axis=1)
            lo = values[order[(cdf >= 0.10).argmax(1)]]
            hi = values[order[(cdf >= 0.90).argmax(1)]]
            rec["covered"][:, j] = (lo <= outcome) & (outcome <= hi)
            rec["width"][:, j] = hi - lo
        ref = "payoff" if arm == "fixed_bands" else "forest"
        hits[arm] = rec
        selected = rec["mean"] > 0
        out = {
            "vs": ref,
            "point": {k: float(v.mean()) for k, v in rec.items()},
            "sizes": {
                str(v): float(rec["crps"][:, j].mean())
                for j, v in enumerate(partition.SIZES)
            },
            "positive_means": int(selected.sum()),
            "actual_when_positive": float(y[selected].mean())
            if selected.any()
            else None,
        }
        if arm != ref:
            out["differences"] = {
                k: compare(hits[ref][k], rec[k], meta, archived)
                for k in ("crps", "crps_positive", "mse", "positive", "risk")
            }
        summary["scores"][arm] = out
    require(
        all(
            np.allclose(
                hits["payoff"][k], hits["fixed_bands"][k], atol=1.0e-10, rtol=0.0
            )
            for k in ("positive", "risk")
        ),
        "Economic marginals moved",
    )
    summary["observed"] = float(y.mean())
    return summary


def archived(frozen, bundle):
    seqs, rows = arrivals_fit.load()
    late = rows["late"]
    x = [q["x"] for q in late]
    future = seqs["late"]
    seen = [[v for v in s if v[0] < 80] for s in future]
    flow, w = f.forecasts(bundle, frozen, x, seen)
    path = HOME / "distribution/outcomes.json.gz"
    require(
        digest(path) == ARCHIVE and len(x) == len(future) == 606, "Late set changed"
    )
    raw = json.loads(gzip.decompress(path.read_bytes()))
    groups = {}
    meta = [[q["day"], groups.setdefault(q["g"], len(groups))] for q in late]
    require(
        raw["meta"] == meta
        and all(
            row[2][0] == r["net"]
            and all(
                r["grid"][j] == [(mask >> bit) & 1 for bit in range(6)]
                for j, (_, mask) in enumerate(row)
            )
            for row, r in zip(raw["states"], late, strict=True)
        ),
        "Late group mismatch",
    )
    stats = evaluate(
        bundle[0][0], flow, w, meta, raw["states"], [f.label(v) for v in future], True
    )
    require(
        abs(stats["scores"]["forest"]["point"]["crps"] - 0.035981619642038096)
        < 1.0e-10,
        "Base CRPS",
    )
    return stats, ARCHIVE, d.REPORT


def later(frozen, bundle, sample):
    path = d.OUT / sample / "inputs.json"
    rec = read(path)
    slot = read(d.PLAN, fit.PLAN)["future"].get(sample)
    if sample != "smoke":
        parent = HOME / (
            "forward/after.json" if sample == "first" else "extension_hour/after.json"
        )
        require(
            rec["slots"] == [slot] and rec["parent"] == digest(parent),
            "Source mismatch",
        )
    require(rec["method"] == PIN and rec["sample"] == sample, "Timing changed")
    flow, w = f.forecasts(bundle, frozen, rec["x"], rec["seen"])
    flow_fit.close(flow.tolist(), rec["forecast"])
    stats = evaluate(
        bundle[0][0], flow, w, rec["meta"], rec["states"], rec["events"], False
    )
    stats["factory"] = rec["factory"]
    return stats, digest(path), d.OUT / sample / "report.json"


def run(sample, verify, refit):
    frozen = load()
    if refit:
        require(sample == "record", "No refitting after test")
        flow_fit.close(frozen, fit.make())
    bundle = payoff_check.load()
    stats, source, filename = (
        archived(frozen, bundle)
        if sample == "record"
        else later(frozen, bundle, sample)
    )
    report = {
        "method": PIN,
        "code": digest(__file__),
        "sample": sample,
        "source": source,
        "metrics": stats,
        "execution_allowed": False,
        "promotion": False,
    }
    if verify:
        flow_fit.close(report, read(filename))
        print("verified", digest(filename))
    else:
        print(check_write(filename, encode(report, pretty=True)))
    print("sample", sample, stats["n"], stats.get("event_counts"))
    for name, q in (stats.get("scores") or {}).items():
        print(
            name,
            *[
                round(q["point"][k], 7)
                for k in ("crps", "crps_positive", "mse", "positive", "risk")
            ],
        )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("sample", choices=("record", "first", "extra", "smoke"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.sample, args.verify, args.refit)
