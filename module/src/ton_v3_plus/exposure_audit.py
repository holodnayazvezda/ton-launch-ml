"""Paired age-80 inventory law. Flow and payment tests are deliberately separate."""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import arrivals_fit, flow_fit, partition, payoff_check, phase_check
from . import exposure_design as d
from . import exposure_fit as fit
from . import exposure_math as m
from . import phase_design as p
from .sources import HOME, check_write

PIN = "1c7540c3391b9dfcd803da4dc7e62003b642d5162e95e42ec4a47e0999ee4cb3"


def frozen():
    conf = read(d.PLAN, fit.PLAN)
    q = read(d.MODEL, PIN)
    require(
        q["time_ns"] < conf["future"]["start"] * 10**9
        and q["code"] == digest(fit.__file__)
        and q["engine"] == digest(m.__file__)
        and q["plan"] == fit.PLAN
        and q["data"] == fit.DATA
        and conf["arms"] == list(d.ARMS)
        and conf["payouts"] == list(d.CASH),
        "Different inventory model",
    )
    return q


def assess(model, flow, weights, meta, answers, events, archived):
    n = len(answers)
    require(n == len(events) == len(meta) == len(flow), "Unmatched exposure rows")
    if n == 0:
        return {"n": 0, "scores": None}
    classes = np.asarray(events, int)
    require(np.isin(classes, np.arange(5)).all(), "Event coverage")
    truth = np.eye(5)[classes]
    labels = np.asarray(answers, np.int64)[:, :, 0] / np.asarray(partition.SIZES)
    train = np.asarray(model["states"], np.int64)
    loss = np.square(flow - truth[:, None, :])
    brier = loss.sum(2)
    summary = {
        "n": n,
        "observed": truth.mean(0).tolist(),
        "brier_state": {},
        "scores": {},
    }

    def delta(a, b):
        return phase_check.compare(a, b, meta, archived)

    for i, name in enumerate(d.ARMS):
        p = flow[:, i]
        require(
            p.shape == (n, 5) and (p > 0).all() and np.all(abs(p.sum(1) - 1) < 1.0e-10),
            "Phase law invalid",
        )
        cal = []
        for j in range(5):
            k = np.digitize(p[:, j], [0.05, 0.1, 0.2, 0.4, 0.6, 0.8])
            cal.append(
                float(np.sum(np.abs(np.bincount(k, weights=p[:, j] - truth[:, j]))) / n)
            )
        cash = delta(brier[:, 2], brier[:, i])
        cash.update(
            log_loss=float(-np.log(p[np.arange(n), classes]).mean()),
            per_event=loss[:, i].mean(0).tolist(),
            actual=truth.mean(0).tolist(),
            estimated=p.mean(0).tolist(),
            ece=cal,
        )
        summary["brier_state"][name] = cash
    book = {}
    for i, name in enumerate(d.CASH):
        rec = {k: np.empty((n, 4)) for k in ("crps", "mse", "positive", "risk", "mean")}
        for j, size in enumerate(partition.SIZES):
            w = weights[j][i]
            values = train[:, j, 0] / size
            outcome = labels[:, j]
            rec["crps"][:, j] = phase_check.e.crps(values, w, outcome)
            rec["mean"][:, j] = w @ values
            rec["mse"][:, j] = (rec["mean"][:, j] - outcome) ** 2
            rec["positive"][:, j] = (w @ (values > 0) - (outcome > 0)) ** 2
            rec["risk"][:, j] = (w @ (values <= -0.2) - (outcome <= -0.2)) ** 2
        book[name] = rec
        ref = {"fixed_bands": "payoff", "ridge_inventory": "ridge8"}.get(name, "forest")
        summary["scores"][name] = {
            "vs": ref,
            "point": {k: float(v.mean()) for k, v in rec.items()},
            "sizes": {
                str(v): float(rec["crps"][:, j].mean())
                for j, v in enumerate(partition.SIZES)
            },
            "positive_means": int((rec["mean"] > 0).sum()),
            "delta": {
                k: delta(book[ref][k], rec[k])
                for k in ("crps", "mse", "positive", "risk")
            }
            if ref != name
            else {},
        }
    return summary


def archived(bundle, q):
    tapes, base = arrivals_fit.load()
    states = fit.load()["late"]
    x = [r["x"] for r in base["late"]]
    prefixes = [[v for v in s if v[0] < 80] for s in tapes["late"]]
    flow, w = m.apply(bundle, phase_check.load(), q, x, prefixes, states)
    path = HOME / "distribution/outcomes.json.gz"
    require(
        digest(path) == phase_check.ARCHIVE and len(x) == len(prefixes) == 606,
        "Changed forecast sample",
    )
    doc = json.loads(gzip.decompress(path.read_bytes()))
    groups = {}
    require(
        doc["meta"]
        == [[v["day"], groups.setdefault(v["g"], len(groups))] for v in base["late"]]
        and all(
            row[2][0] == r["net"]
            for row, r in zip(doc["states"], base["late"], strict=True)
        ),
        "Wrong outcomes",
    )
    stats = assess(
        bundle[0][0],
        flow,
        w,
        doc["meta"],
        doc["states"],
        [m.phase_math.label(s) for s in tapes["late"]],
        True,
    )
    require(
        abs(stats["brier_state"]["forest"]["model"] - 0.4267966327409099) < 1.0e-10
        and abs(stats["scores"]["forest"]["point"]["crps"] - 0.035981619642038096)
        < 1.0e-10,
        "Mismatched control",
    )
    return stats, d.REPORT, digest(path)


def later(bundle, q, sample):
    parent = p.OUT / sample / "inputs.json"
    rec = read(parent)
    path = d.OUT / sample / "inputs.json"
    extra = read(path)
    require(
        extra["method"] == PIN
        and rec["sample"] == extra["sample"] == sample
        and rec["method"] == phase_check.PIN
        and extra["phase"] == digest(parent),
        "Source mismatch",
    )
    if sample != "smoke":
        require(
            rec["slots"] == [read(d.PLAN, fit.PLAN)["future"][sample]],
            "Forecast period",
        )
    flow, w = m.apply(
        bundle, phase_check.load(), q, rec["x"], rec["seen"], extra["states"]
    )
    flow_fit.close(flow.tolist(), extra["forecast"])
    stats = assess(
        bundle[0][0], flow, w, rec["meta"], rec["states"], rec["events"], False
    )
    stats["factory"] = rec["factory"]
    return stats, d.OUT / sample / "report.json", digest(path)


def run(sample, verify, refit):
    q = frozen()
    if refit:
        require(sample == "record", "No updating")
        flow_fit.close(fit.make(), q)
    bundle = payoff_check.load()
    stats, filename, source = (
        archived(bundle, q) if sample == "record" else later(bundle, q, sample)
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
    print("sample", sample, stats["n"])
    for k, v in stats.get("brier_state", {}).items():
        print(k, round(v["model"], 6), round(v["log_loss"], 6))
    for k, v in (stats.get("scores") or {}).items():
        print(
            k, *[round(v["point"][j], 7) for j in ("crps", "mse", "positive", "risk")]
        )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("sample", choices=("record", "first", "extra", "smoke"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--refit", action="store_true")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        run(a.sample, a.verify, a.refit)
