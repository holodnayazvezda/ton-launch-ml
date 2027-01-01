"""Rolling evaluation of loss corrections. Read-only replay after freezing."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require, utc

from . import cash_report, flow_fit, matrix, partition, resolution, support_study
from . import hazard_design as d
from . import hazard_math as h
from .sources import check_write

PLAN = "936067699e4640da18a2a6b1b9b955745a6838b89f3332daccd6805fd417e7b7"


def spec():
    doc = read(d.PLAN, PLAN)
    require(
        doc["code"] == digest(d.__file__)
        and doc["history"] == cash_report.ROLL
        and doc["late"] == cash_report.LATE
        and doc["revisions"] == resolution.PIN
        and doc["states"] == support_study.DATA
        and doc["sizes"] == list(partition.SIZES)
        and doc["l2"] == d.L2
        and doc["arms"] == list(d.RULE),
        "Risk experiment changed",
    )
    return doc


def history():
    _, a = support_study.validate()
    z = matrix.load()
    g, _, _ = cash_report.load("rolling", False)
    require(
        np.array_equal(z.ds.launch, g["id"])
        and np.array_equal(g["j"], z.j)
        and np.array_equal(z.ds.ready, g["t"] + 1025)
        and np.array_equal(z.ds.key[z.ds.launch], z.key[z.lookup])
        and np.all((g["t"] // 86400 - 1) * 86400 == z.ds.rowcut),
        "Unexpected observation clock",
    )
    f = h.design(g, [a["states"][i] for i in z.lookup])
    return g, f, z.ds.rowcut


def lock(g, f, verify):
    cfg = spec()
    if verify:
        require(d.MODEL.exists(), "Missing fitted parameters")
    prior = read(d.MODEL) if d.MODEL.exists() else None
    fit = h.fit(g, f, cfg["cutoff"])
    ns = prior["time_ns"] if prior else time.time_ns()
    require(
        cfg["time_ns"] <= ns < cfg["future"]["start"] * 10**9
        and fit["latest_label"] <= cfg["cutoff"]
        and fit["n"] == cfg["n"],
        "Clock or row mismatch",
    )
    info = {
        "time_ns": ns,
        "code": digest(__file__),
        "engine": digest(h.__file__),
        "design": PLAN,
        "columns": list(h.COMMON + h.GEOMETRY),
        "model": fit,
        "execution_allowed": False,
        "promotion": False,
    }
    if prior:
        flow_fit.close(info, prior)
        return prior
    print(check_write(d.MODEL, encode(info, pretty=True)), flush=True)
    return info


def rolling(g, f, cuts):
    out = np.full((len(cuts), len(d.RULE) + 1), np.nan)
    cold = 0
    for i, cut in enumerate(np.unique(cuts)):
        fit = h.fit(g, f, cut)
        ix = cuts == cut
        if fit:
            require(fit["latest_label"] <= cut, "Lookahead")
        else:
            cold += len(np.unique(g["id"][ix]))
        out[ix] = h.predict(f, fit, ix)
        if (i + 1) % 50 == 0:
            print("loss15", i + 1, flush=True)
    require(np.isfinite(out).all(), "Lost rows")
    return out, cold


def details(g, f, pred, truth, ix, ci):
    if not ix.any():
        return {"n": 0, "profiles": 0}
    _, inv, cts = np.unique(g["id"][ix], return_inverse=True, return_counts=True)
    w = 1 / cts[inv]
    group, k = np.unique(g["creator"][ix], return_inverse=True)
    day = g["t"][ix] // 86400
    week = (day + 3) // 7
    y = truth[ix, 5]
    u = truth[ix, 2]
    p = pred[ix, : len(d.RULE)]
    q = pred[ix, -1]
    exclude = ~f["eligible"][ix]
    err = (p - y[:, None]) ** 2
    delta = err - err[:, 0, None]
    issuer_ci = cash_report.ci95(delta, w, k) if ci else None
    week_ci = (
        cash_report.ci95(delta, w, week) if ci and len(np.unique(week)) >= 4 else None
    )

    def avg(a):
        return float(np.average(a, weights=w))

    out = {
        "n": len(cts),
        "profiles": len(ix.nonzero()[0]),
        "issuers": len(group),
        "risk": avg(y),
        "events": int(y.sum()),
        "unknown": int(u.sum()),
        "assumed_safe": int(exclude.sum()),
        "violations": int(((y > u) & exclude).sum()),
        "writeoff_brier_before": avg((f["u"][ix] - u) ** 2),
        "writeoff_brier_after": avg((q - u) ** 2),
        "arms": {},
    }
    by_group = np.bincount(k, weights=w)
    for j, key in enumerate(d.RULE):
        b = avg(err[:, j])
        probability = p[:, j]
        clipped = np.clip(probability, 1e-12, 1 - 1e-12)
        record = {
            "brier": b,
            "mean": avg(probability),
            "bias": avg(probability - y),
            "log_loss": avg(-y * np.log(clipped) - (1 - y) * np.log1p(-clipped)),
            "ap": float(
                average_precision_score(y, np.round(probability, 10), sample_weight=w)
            )
            if y.any()
            else None,
        }
        out["arms"][key] = record
        if j == 0:
            continue
        baseline = out["arms"]["v3"]["brier"]
        marginal = delta[:, j]
        by = np.bincount(k, weights=w * marginal)
        chosen = np.argsort(by, kind="stable")[:10]
        keep = ~np.isin(k, chosen)
        omit = (
            [
                float(np.average(marginal[day != d], weights=w[day != d]))
                for d in np.unique(day)
            ]
            if ci and len(np.unique(day)) > 1
            else []
        )
        record.update(
            {
                "change_pct": 100 * (b / baseline - 1) if baseline > 0 else None,
                "delta": avg(marginal),
                "issuer_ci95": issuer_ci[j] if issuer_ci else None,
                "week_ci95": week_ci[j] if week_ci else None,
                "issuer_equal_delta": float(np.mean(by / by_group)),
                "drop_10_delta": float(np.average(marginal[keep], weights=w[keep]))
                if keep.any()
                else None,
                "omit_one_day": [min(omit), max(omit)] if omit else None,
            }
        )
    return out


def evaluate(g, f, pred, truth, *, past):
    if len(pred) == 0:
        return {"all": {"n": 0, "profiles": 0}}
    require(
        np.array_equal(pred[:, 0], f["base"]) and np.all(truth[:, 2] <= truth[:, 5]),
        "Risk alignment",
    )
    filters = {
        "all": g["j"] >= 0,
        "fee300": g["fee"] == 300,
        "watch": g["selected"].astype(bool),
        "unknown": truth[:, 2] == 1,
        "known": truth[:, 2] == 0,
        "no_loss_if_ordinary": ~f["eligible"],
        "can_lose": f["eligible"],
    }
    if past:
        filters["december"] = g["t"] >= utc("2026-12-01")
    filters.update({str(s): g["j"] == j for j, s in enumerate(partition.SIZES)})
    return {
        key: details(g, f, pred, truth, mask, ci=(key in ("all", "fee300", "december")))
        for key, mask in filters.items()
    }


def latest(model):
    g, _, _ = cash_report.load("late", False)
    _, a = support_study.validate()
    raw, corr = resolution.late_rows()
    f = h.design(g, [a["late"][i] for i in g["id"]])
    require(
        np.array_equal(g["truth"], support_study.truth(raw))
        and np.min(g["t"]) >= spec()["cutoff"],
        "Late alignment",
    )
    p = h.predict(f, model, slice(None))
    return {
        k: evaluate(g, f, p, support_study.truth(r), past=False)
        for k, r in zip(("late", "corrected"), (raw, corr), strict=True)
    }


def run(verify, only_fit):
    g, f, cuts = history()
    info = lock(g, f, verify)
    if only_fit:
        return
    pred, n = rolling(g, f, cuts)
    report = {
        "input": digest(d.MODEL),
        "cold": n,
        "days": len(np.unique(cuts)),
        "rolling": evaluate(g, f, pred, g["truth"], past=True),
        **latest(info["model"]),
        "execution_allowed": False,
        "promotion": False,
    }
    if verify:
        flow_fit.close(report, read(d.REPORT))
        print("verified", digest(d.REPORT))
    else:
        print(check_write(d.REPORT, encode(report, pretty=True)))
    for sample in ("rolling", "late", "corrected"):
        a = report[sample]["all"]
        print(
            sample,
            a["n"],
            a["events"],
            a["violations"],
            [(k, round(v["brier"], 7)) for k, v in a["arms"].items()],
        )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--lock", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.verify, args.lock)
