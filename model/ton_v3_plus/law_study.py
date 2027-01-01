"""Age-15 cash calibration at fixed economic marginals, same outcome archive."""

import argparse
import sys
import time
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require, utc

from . import (
    cash_curve,
    cash_data,
    cash_fit,
    cash_report,
    day_design,
    flow_fit,
    matrix,
    partition,
    resolution,
    support_study,
)
from . import law_design as d
from . import law_math as m
from .sources import HOME, check_write

PLAN = "008fcd0e4e32847a73943eb97a91537efd138b06b2ccb1eff5fe25dd10b84a99"


def input_data():
    spec = read(d.DESIGN, PLAN)
    _, states = support_study.validate()
    z = matrix.load()
    require(
        spec["code"] == digest(d.__file__)
        and spec["data"] == support_study.DATA
        and spec["history"] == cash_report.ROLL
        and spec["late"] == cash_report.LATE
        and spec["cap"] == day_design.CAP
        and spec["prior"] == d.STRENGTH
        and len(states["states"]) == len(z.ready),
        "Cash sources differ",
    )
    return spec, z, states


def pools(z, states, cut):
    return [m.prepare(z, states["states"], cut, j) for j in range(4)]


def lock(spec, z, states, verify):
    ns = read(d.FREEZE)["time_ns"] if d.FREEZE.exists() else time.time_ns()
    require(
        spec["time_ns"] <= ns < spec["future"]["start"] * 10**9, "Late registration"
    )
    end = spec["cutoff"]
    require(cash_fit.atoms(z, end) == cash_data.model()[1], "Different cash archive")
    mapping = pools(z, states, end)
    checksum = sha256(
        encode(
            [
                {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in pool.items()
                }
                for pool in mapping
            ]
        )
    ).hexdigest()
    info = {
        "time_ns": ns,
        "code": digest(__file__),
        "engine": digest(m.__file__),
        "design": PLAN,
        "forecast": cash_data.PIN,
        "pools": checksum,
        "execution_allowed": False,
        "promotion": False,
    }
    if verify:
        require(info == read(d.FREEZE), "Frozen law experiment differs")
        return digest(d.FREEZE)
    return check_write(d.FREEZE, encode(info, pretty=True))


def baseline(values, stored):
    reference = stored["data"][:, 3, [0, 1, 2, 3, 4, 7, 9, 10]]
    actual = values[:, 0, :][:, [0, 1, 2, 3, 4, 9, 10, 11]]
    require(
        actual.shape == reference.shape and np.all(abs(actual - reference) < 1e-10),
        "Cash baseline changed",
    )


def details(g, values, sel, ci):
    if not sel.any():
        return {"n": 0, "profiles": 0}
    ids, a, counts = np.unique(g["id"][sel], return_inverse=True, return_counts=True)
    by, groups = np.unique(g["creator"][sel], return_inverse=True)
    w = 1 / counts[a]
    data = values[sel]
    date = g["t"][sel] // 86400
    week = (date + 3) // 7
    report = {"n": len(ids), "profiles": len(a), "issuers": len(by), "arms": {}}

    def avg(x):
        return float(np.average(x, weights=w))

    for j, key in enumerate(d.ARMS):
        val = data[:, j, :]
        point = {name: avg(val[:, i]) for i, name in enumerate(m.FIELDS)}
        rec = {"point": point}
        report["arms"][key] = rec
        if not j:
            continue
        delta = val[:, :8] - data[:, 0, :8]
        issuer = cash_report.ci95(delta, w, groups) if ci else None
        wc = (
            cash_report.ci95(delta, w, week)
            if ci and len(np.unique(week)) >= 4
            else None
        )
        rec["paired"] = {}
        for i, k in enumerate(m.FIELDS[:8]):
            x = delta[:, i]
            ref = report["arms"]["base"]["point"][k]
            costs = np.bincount(groups, weights=w * x)
            keep = ~np.isin(groups, np.argsort(costs, kind="stable")[:10])
            days = np.unique(date)
            excluded = (
                [float(np.average(x[date != u], weights=w[date != u])) for u in days]
                if i == 0 and ci and len(days) > 1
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


def summarize(g, v, *, rolling, intervals):
    if len(v) == 0:
        return {"all": {"n": 0, "profiles": 0}}
    groups = {
        "all": g["j"] >= 0,
        "fee300": g["fee"] == 300,
        "watch": g["selected"].astype(bool),
    }
    groups.update({str(s): g["j"] == j for j, s in enumerate(partition.SIZES)})
    if rolling:
        groups["december"] = g["t"] >= utc("2026-12-01")
    return {
        k: details(g, v, sel, intervals and k in ("all", "december", "fee300"))
        for k, sel in groups.items()
    }


def roll(z, states):
    g, _, _ = cash_report.load("rolling", False)
    s = z.ds
    require(
        np.array_equal(s.key[s.launch], z.key[z.lookup])
        and np.array_equal(s.launch, g["id"])
        and np.array_equal(z.j, g["j"]),
        "Historical identities",
    )
    source = HOME / "scores.npz"
    require(
        digest(source) == read(cash_fit.OUT / "design.json", cash_curve.PLAN)["source"],
        "Rolling heads",
    )
    with np.load(source, allow_pickle=False) as archive:
        risk = archive["reference"][1]
        plus = archive["promoted"][4]
    cut = s.rowcut
    values = np.full((len(cut), len(d.ARMS), len(m.FIELDS)), np.nan)
    for index, t in enumerate(np.unique(cut)):
        ids = np.flatnonzero(cut == t)
        require(np.all(s.ready[ids] > t) and np.all(g["t"][ids] >= t), "Lookahead")
        rows = [
            {
                "id": int(z.lookup[i]),
                "j": int(z.j[i]),
                "fee": int(g["fee"][i]),
                "law": s.v[i],
                "risk": float(risk[i]),
                "plus": float(plus[i]),
                "flag": int(s.status[i]),
                "net": min(int(s.pnl[i]), partition.SIZES[z.j[i]]),
            }
            for i in ids
        ]
        values[ids] = m.evaluate(rows, states["states"], pools(z, states, int(t)))
        if (index + 1) % 25 == 0:
            print("law15", index + 1, flush=True)
    baseline(values, g)
    return summarize(g, values, rolling=True, intervals=True)


def run(verify, only_fit):
    spec, z, states = input_data()
    code = lock(spec, z, states, verify)
    print(code, flush=True)
    if only_fit:
        return
    g, _, _ = cash_report.load("late", False)
    bins = pools(z, states, spec["cutoff"])
    doc = {"model": code, "execution_allowed": False, "promotion": False}
    for key, rows in zip(("late", "corrected"), resolution.late_rows(), strict=True):
        values = m.evaluate(rows, states["late"], bins)
        if key == "late":
            baseline(values, g)
            before = values
        else:
            require(
                np.all(abs(before[:, :, 9:] - values[:, :, 9:]) < 1.0e-10),
                "Outcome leakage",
            )
        doc[key] = summarize(g, values, rolling=False, intervals=True)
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
