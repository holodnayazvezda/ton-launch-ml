"""Paired distribution metrics on unchanged rolling and late payout forecasts."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require, utc

from . import (
    cash_curve,
    cash_data,
    cash_fit,
    cash_report,
    flow_fit,
    matrix,
    partition,
    resolution,
    support_bound,
)
from . import support_calc as c
from . import support_design as d
from .sources import HOME, check_write

PLAN = "a37874f737331cc532699e11a2eac9d4f826b2ee1a11a557c19a52d2ba3df7ee"
DATA = "b469d7bb8375dd39e195c483b04e7b68760e013a1d64e9901856d811b58544ce"


def validate():
    spec = read(d.PLAN, PLAN)
    require(
        spec["code"] == digest(d.__file__)
        and spec["stamp"] == cash_data.PIN
        and spec["rolling"] == cash_report.ROLL
        and spec["late"] == cash_report.LATE
        and spec["corrections"] == resolution.PIN
        and digest(d.EVIDENCE) == DATA,
        "Changed cash inputs",
    )
    doc = json.loads(gzip.decompress(d.EVIDENCE.read_bytes()))
    require(
        doc["engine"] == digest(support_bound.__file__)
        and doc["matrix"] == digest(matrix.MANIFEST)
        and len(doc["states"]) == 11624
        and len(doc["late"]) == 503
        and doc["plan"] == PLAN,
        "State projections",
    )
    return spec, doc


def lock(verify=False):
    conf, _ = validate()
    if verify:
        require(d.PREDICTION.exists(), "No protocol")
    ns = read(d.PREDICTION)["time_ns"] if d.PREDICTION.exists() else time.time_ns()
    require(
        conf["time_ns"] <= ns < conf["future"]["start"] * 10**9, "Prospective timing"
    )
    record = {
        "plan": PLAN,
        "input": DATA,
        "operator": digest(c.__file__),
        "code": digest(__file__),
        "law": cash_data.PIN,
        "time_ns": ns,
        "promotion": False,
        "execution_allowed": False,
    }
    if verify:
        require(record == read(d.PREDICTION), "Study changed")
        return digest(d.PREDICTION)
    return check_write(d.PREDICTION, encode(record, pretty=True))


def baseline(values, stored):
    actual = stored["data"][:, 3, [0, 1, 6, 7, 12, 9]]
    require(
        values.shape == (len(actual), 3, len(c.FIELDS))
        and (len(actual) == 0 or abs(values[:, 0, :6] - actual).max() < 2e-10),
        "Changed incumbent cash law",
    )


def paired(data, metrics, truth, floor, supported, sel, *, intervals):
    if not sel.any():
        return {"n": 0, "profiles": 0}
    _, ix, count = np.unique(data["id"][sel], return_inverse=True, return_counts=True)
    stake = np.asarray(partition.SIZES)[data["j"][sel]]
    labels = truth[sel]
    z = metrics[sel]
    roi = labels[:, 0]
    risk = labels[:, 5]
    y = np.rint(roi * stake).astype("i8")
    known = labels[:, 2] == 0
    below = known & (y < floor[sel])
    g, idx = np.unique(data["creator"][sel], return_inverse=True)
    w = 1 / count[ix]
    t = data["t"][sel]
    week = t // 604800
    day = t // 86400
    by_creator = np.bincount(idx, weights=w)

    def mean(a):
        return float(np.average(a, weights=w))

    result = {
        "n": len(count),
        "profiles": len(ix),
        "groups": len(g),
        "unsupported": int((~supported[sel]).sum()),
        "inside_gap": int(below.sum()),
        "unknown": int((~known).sum()),
        "cash20": int(risk.sum()),
        "conditional_excludes_loss20": int(
            np.sum((5 * floor[sel] > -stake) & supported[sel])
        ),
        "risk_rate": mean(risk),
        "actual_mean": mean(roi),
        "arms": {},
    }
    for i, arm in enumerate(c.ARMS):
        q = z[:, i]
        raw = {
            "crps": mean(q[:, 0]),
            "mse": mean(q[:, 1]),
            "risk_error": mean(q[:, 2]),
            "mean": mean(q[:, 3]),
            "risk": mean(q[:, 4]),
            "signed_error": mean(q[:, 3] - roi),
            "minimum_mass": mean(q[:, 5]),
            "gap_mass": mean(q[:, 6]),
            "ap_risk": float(
                average_precision_score(risk, np.round(q[:, 4], 12), sample_weight=w)
            )
            if risk.sum()
            else None,
        }
        result["arms"][arm] = raw
        if not i:
            continue
        diff = q[:, :3] - z[:, 0, :3]
        ci = cash_report.ci95(diff, w, idx) if intervals else None
        wc = (
            cash_report.ci95(diff, w, week)
            if intervals and len(np.unique(week)) >= 4
            else None
        )
        for j, key in enumerate(c.FIELDS[:3]):
            delta = diff[:, j]
            b = np.bincount(idx, weights=w * delta)
            keep = ~np.isin(idx, np.argsort(b, kind="stable")[:10])
            days = np.unique(day)
            loo = (
                [float(np.average(delta[day != a], weights=w[day != a])) for a in days]
                if len(days) > 1
                else []
            )
            prior = result["arms"]["base"][key]
            raw["vs_" + key] = {
                "change_pct": 100 * (raw[key] / prior - 1) if prior > 0 else None,
                "delta": mean(delta),
                "worse_profiles": int(np.sum(delta > 1e-10)),
                "better_profiles": int(np.sum(delta < -1e-10)),
                "issuer_ci95": ci[j] if ci else None,
                "week_ci95": wc[j] if wc else None,
                "equal_creator_delta": float(np.mean(b / by_creator)),
                "drop_10_delta": float(np.average(delta[keep], weights=w[keep]))
                if keep.any()
                else None,
                "omit_one_day": [min(loo), max(loo)] if loo else None,
            }
    return result


def summarize(ref, values, observed, bounds, supported, history, intervals):
    if len(values) == 0:
        return {"all": {"n": 0, "profiles": 0}}
    selections = {
        "all": ref["j"] >= 0,
        "fee300": ref["fee"] == 300,
        "known": observed[:, 2] == 0,
        "unknown": observed[:, 2] == 1,
        "watch": ref["selected"].astype(bool),
    }
    selections.update(
        {str(stake): ref["j"] == j for j, stake in enumerate(partition.SIZES)}
    )
    if history:
        selections["december"] = ref["t"] >= utc("2026-12-01")
    return {
        k: paired(
            ref,
            values,
            observed,
            bounds,
            supported,
            sel,
            intervals=intervals and k in ("all", "fee300", "december"),
        )
        for k, sel in selections.items()
    }


def truth(rows):
    a = np.empty((len(rows), 6), float)
    for i, r in enumerate(rows):
        value = r["net"]
        stake = partition.SIZES[r["j"]]
        a[i] = [
            value / stake,
            5 * value >= stake,
            r["flag"] == 1,
            r["flag"] == 0,
            value > 0,
            5 * value <= -stake,
        ]
    return a


def archive():
    _, states = validate()
    group, _, _ = cash_report.load("late", False)
    _, atoms = cash_data.model()
    out = {}
    for k, rows in zip(("late", "corrected"), resolution.late_rows(), strict=True):
        values, floor, applied = c.parameters(rows, atoms, states["late"])
        y = truth(rows)
        if k == "late":
            baseline(values, group)
            require(np.array_equal(group["truth"], y), "Different observations")
            reference = values
        else:
            require(
                abs(values[:, :, 3:] - reference[:, :, 3:]).max() < 1e-11,
                "Changed predictions before corrections",
            )
        out[k] = summarize(group, values, y, floor, applied, False, True)
    return out


def rolling():
    _, states = validate()
    g, _, _ = cash_report.load("rolling", False)
    z = matrix.load()
    s = z.ds
    require(
        len(z.key) == len(states["states"])
        and np.array_equal(s.key[s.launch], z.key[z.lookup])
        and np.array_equal(s.launch, g["id"])
        and np.array_equal(z.j, g["j"]),
        "Historical identities",
    )
    scores = HOME / "scores.npz"
    require(
        digest(scores) == read(cash_fit.OUT / "design.json", cash_curve.PLAN)["source"],
        "Rolling heads",
    )
    with np.load(scores, allow_pickle=False) as f:
        risk = f["reference"][1]
        plus = f["promoted"][4]
    cut = s.rowcut
    values = np.zeros((len(cut), 3, len(c.FIELDS)), float)
    applied = np.zeros(len(cut), bool)
    bounds = np.zeros(len(cut), np.int64)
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
                "net": min(int(s.pnl[i]), partition.SIZES[z.j[i]]),
            }
            for i in ids
        ]
        values[ids], bounds[ids], applied[ids] = c.parameters(
            rows, cash_fit.atoms(z, int(t)), states["states"]
        )
        if (index + 1) % 50 == 0:
            print("history", index + 1, flush=True)
    baseline(values, g)
    return summarize(g, values, g["truth"], bounds, applied, True, True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        pin = lock(args.verify)
        if args.lock:
            print(pin)
            return
        result = {
            "method": pin,
            "execution_allowed": False,
            "promotion": False,
            **archive(),
            "rolling": rolling(),
        }
    if args.verify:
        flow_fit.close(result, read(d.REPORT))
        print("verified", digest(d.REPORT))
    else:
        print(check_write(d.REPORT, encode(result, pretty=True)))
    for k in ("rolling", "late", "corrected"):
        a = result[k]["all"]
        print(k, a["n"], a["inside_gap"], a["unsupported"], a["unknown"])
        for arm, r in a["arms"].items():
            print(
                arm,
                *[r[f] for f in ("crps", "mse", "risk_error", "minimum_mass", "mean")],
            )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    main()
