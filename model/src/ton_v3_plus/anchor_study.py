"""Paired evaluation of the constrained CDF, preserving the original decisions."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require, utc

from . import anchor_design as d
from . import anchor_math as m
from . import cash_report, flow_fit, law_follow, law_math, partition, resolution
from . import law_study as s
from .sources import HOME, check_write

PLAN = "35e0d7e7a39f0d9aa6cf3ce8c63215e56e00f78a363e247021e6712061da56d4"


def lock(verify):
    spec, z, states = s.input_data()
    parent = s.lock(spec, z, states, True)
    own = read(d.PLAN, PLAN)
    ns = read(d.FREEZE)["time_ns"] if d.FREEZE.exists() else time.time_ns()
    require(
        own["code"] == digest(d.__file__)
        and own["law"] == parent == law_follow.PIN
        and own["time_ns"] <= ns < own["future"]["start"] * 10**9
        and own["future"] == spec["future"],
        "Timing or code mismatch",
    )
    fit = {
        "time_ns": ns,
        "code": digest(__file__),
        "engine": digest(m.__file__),
        "plan": PLAN,
        "forecast": parent,
        "execution_allowed": False,
        "promotion": False,
    }
    if verify:
        require(fit == read(d.FREEZE), "Changed estimator")
    else:
        check_write(d.FREEZE, encode(fit, pretty=True))
    return spec, z, states, digest(d.FREEZE)


def compare(g, values, clipped, shifts, sel, intervals):
    if not sel.any():
        return {"n": 0, "profiles": 0}
    ids, index, counts = np.unique(
        g["id"][sel], return_inverse=True, return_counts=True
    )
    by, groups = np.unique(g["creator"][sel], return_inverse=True)
    w = 1 / counts[index]
    data = values[sel]
    date = g["t"][sel] // 86400
    week = (date + 3) // 7
    report = {
        "n": len(ids),
        "profiles": len(index),
        "issuers": len(by),
        "v3_clipped": int(clipped[sel].sum()),
        "max_shift": np.max(np.abs(shifts[sel]), axis=0).tolist(),
        "arms": {},
    }

    def avg(x):
        return float(np.average(x, weights=w))

    for j, key in enumerate(d.ARMS):
        v = data[:, j, :]
        point = {
            name: avg(v[:, i])
            for i, name in enumerate(
                (*law_math.FIELDS, "mass_worst_settled", "mass_at_max")
            )
        }
        rec = {"point": point}
        report["arms"][key] = rec
        if not j:
            continue
        diff = v[:, :8] - data[:, 0, :8]
        issuer = cash_report.ci95(diff, w, groups) if intervals else None
        wc = (
            cash_report.ci95(diff, w, week)
            if intervals and len(np.unique(week)) >= 4
            else None
        )
        rec["paired"] = {}
        for i, k in enumerate(law_math.FIELDS[:8]):
            x = diff[:, i]
            ref = report["arms"]["base"]["point"][k]
            costs = np.bincount(groups, weights=w * x)
            keep = ~np.isin(groups, np.argsort(costs, kind="stable")[:10])
            days = np.unique(date)
            excluded = (
                [float(np.average(x[date != u], weights=w[date != u])) for u in days]
                if i == 0 and intervals and len(days) > 1
                else []
            )
            rec["paired"][k] = {
                "delta": avg(x),
                "change_pct": 100 * (point[k] / ref - 1.0) if ref > 0 else None,
                "issuer_ci95": issuer[i] if issuer else None,
                "week_ci95": wc[i] if wc else None,
                "issuer_equal_delta": float(
                    np.mean(costs / np.bincount(groups, weights=w))
                ),
                "drop_10_delta": float(np.average(x[keep], weights=w[keep]))
                if keep.any()
                else None,
                "omit_one_day": [min(excluded), max(excluded)] if excluded else None,
            }
    return report


def summarize(g, out, *, history, intervals):
    values, clipped, shifts = out
    if len(values) == 0:
        return {"all": {"n": 0, "profiles": 0}}
    groups = {
        "all": g["j"] >= 0,
        "fee300": g["fee"] == 300,
        "watch": g["selected"].astype(bool),
    }
    groups.update({str(s): g["j"] == j for j, s in enumerate(partition.SIZES)})
    if history:
        groups["december"] = g["t"] >= utc("2026-12-01")
    return {
        k: compare(
            g,
            values,
            clipped,
            shifts,
            ix,
            intervals and k in ("all", "december", "fee300"),
        )
        for k, ix in groups.items()
    }


def roll(z, states):
    g, _, _ = cash_report.load("rolling", False)
    ds = z.ds
    require(
        np.array_equal(ds.key[ds.launch], z.key[z.lookup])
        and np.array_equal(ds.launch, g["id"])
        and np.array_equal(z.j, g["j"]),
        "Historical identities",
    )
    source = HOME / "scores.npz"
    require(
        digest(source)
        == read(s.cash_fit.OUT / "design.json", s.cash_curve.PLAN)["source"],
        "Rolling heads",
    )
    with np.load(source, allow_pickle=False) as archive:
        risk = archive["reference"][1]
        plus = archive["promoted"][4]
        require(np.array_equal(g["roi"], archive["reference"][0]), "Different ROI")
    cut = ds.rowcut
    values = np.full((len(cut), len(d.ARMS), len(law_math.FIELDS) + 2), np.nan)
    clipped = np.zeros(len(cut), bool)
    shifts = np.empty((len(cut), 3))
    for index, t in enumerate(np.unique(cut)):
        ids = np.flatnonzero(cut == t)
        require(np.all(ds.ready[ids] > t) and np.all(g["t"][ids] >= t), "Lookahead")
        rows = [
            {
                "id": int(z.lookup[i]),
                "j": int(z.j[i]),
                "fee": int(g["fee"][i]),
                "law": ds.v[i],
                "risk": float(risk[i]),
                "plus": float(plus[i]),
                "flag": int(ds.status[i]),
                "roi": float(g["roi"][i]),
                "net": min(int(ds.pnl[i]), partition.SIZES[z.j[i]]),
            }
            for i in ids
        ]
        values[ids], clipped[ids], shifts[ids] = m.evaluate(
            rows, states["states"], s.pools(z, states, int(t))
        )
        if (index + 1) % 25 == 0:
            print("anchor15", index + 1, flush=True)
    s.baseline(values, g)
    return summarize(g, (values, clipped, shifts), history=True, intervals=True)


def run(verify, only_fit):
    spec, z, states, code = lock(verify)
    print(code, flush=True)
    if only_fit:
        return
    g, _, _ = cash_report.load("late", False)
    bins = s.pools(z, states, spec["cutoff"])
    doc = {"model": code, "execution_allowed": False, "promotion": False}
    for key, rows in zip(("late", "corrected"), resolution.late_rows(), strict=True):
        out = m.evaluate(rows, states["late"], bins)
        if key == "late":
            s.baseline(out[0], g)
            before = out[0]
        else:
            require(
                np.all(abs(before[:, :, 9:] - out[0][:, :, 9:]) < 1.0e-10),
                "Outcome leakage",
            )
        doc[key] = summarize(g, out, history=False, intervals=True)
    doc["rolling"] = roll(z, states)
    if verify:
        flow_fit.close(doc, read(d.REPORT))
        print("verified", digest(d.REPORT))
    else:
        print(check_write(d.REPORT, encode(doc, pretty=True)))
    for k in ("rolling", "late", "corrected"):
        a = doc[k]["all"]
        print(
            k,
            a["n"],
            a["v3_clipped"],
            [(name, round(v["point"]["crps"], 7)) for name, v in a["arms"].items()],
        )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--lock", action="store_true")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        run(a.verify, a.lock)
