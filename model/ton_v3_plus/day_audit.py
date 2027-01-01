"""Paired sensitivity to a single calendar cap for all estimators."""

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import (
    arrivals_fit,
    demand_check,
    exposure_audit,
    exposure_design,
    exposure_fit,
    flow_fit,
    partition,
    payoff_check,
    phase_check,
    phase_design,
    phase_math,
)
from . import day_design as d
from . import day_fit as fit
from . import day_math as m
from .sources import HOME, check_write

PIN = "0f9d3e478e14337a7263e8339f0c50adaa19e5fc16bdd215c349ffec2f569e31"
DEMAND = ("ridge", "original", "day_process", "blend", "day_blend")


def model():
    spec = read(d.PLAN, fit.PLAN)
    info = read(d.FREEZE, PIN)
    require(
        spec["code"] == digest(d.__file__)
        and info["engine"] == digest(m.__file__)
        and info["plan"] == fit.PLAN
        and info["code"] == digest(fit.__file__)
        and info["time_ns"] < spec["future"]["start"] * 10**9
        and spec["arms"] == list(d.NAMES)
        and spec["payouts"] == list(d.CASH),
        "Different estimator",
    )
    return info


def assess(forest, out, meta, labels, codes, external, fit, archived):
    flow, weights, demand = out
    n = len(flow)
    require(
        n == len(meta) == len(labels) == len(codes) == len(external),
        "Unpaired forecasts",
    )
    if n == 0:
        return {"n": 0, "scores": None}

    def delta(a, b):
        return phase_check.compare(a, b, meta, archived)

    target = np.eye(5)[codes]
    error = np.square(flow - target[:, None, :]).sum(2)
    result = {
        "n": n,
        "observed": target.mean(0).tolist(),
        "brier_state": {},
        "scores": {},
        "demand": {},
    }
    for i, name in enumerate(d.NAMES):
        r = delta(error[:, 2], error[:, i])
        r["estimate"] = flow[:, i].mean(0).tolist()
        r["log_loss"] = float(-np.log(flow[np.arange(n), i, codes]).mean())
        result["brier_state"][name] = r
    truth = np.array(labels, np.int64)[:, :, 0] / np.array(partition.SIZES)
    y = np.asarray(external, dtype=float)
    require(np.isin(y, [0.0, 1.0]).all(), "Unknown external buy")
    for i, key in enumerate(DEMAND):
        ref = (0, 0, 1, 0, 3)[i]
        prob = demand[:, i]
        high = prob >= fit["demand_q90"][i]
        v = truth[:, 2]
        q = delta((y - demand[:, ref]) ** 2, (y - prob) ** 2)
        q.update(
            vs=DEMAND[ref],
            predicted=float(prob.mean()),
            observed=float(y.mean()),
            ap=demand_check.precision(y, np.round(prob, 12)) if y.any() else None,
            top={
                "n": int(high.sum()),
                "hits": int(y[high].sum()),
                "positive": int((v[high] > 0).sum()),
                "roi": float(v[high].mean()) if high.any() else None,
            },
        )
        result["demand"][key] = q
    train = np.asarray(forest["states"], np.int64)
    hits = {}
    for i, key in enumerate(d.CASH):
        rec = {k: np.empty((n, 4)) for k in ("crps", "mse", "positive", "risk", "mean")}
        for j, size in enumerate(partition.SIZES):
            w = weights[j][i]
            require((w >= 0).all() and np.all(abs(w.sum(1) - 1) < 1.0e-10), "Cash mass")
            values = train[:, j, 0] / size
            outcome = truth[:, j]
            rec["crps"][:, j] = phase_check.e.crps(values, w, outcome)
            rec["mean"][:, j] = w @ values
            rec["mse"][:, j] = (rec["mean"][:, j] - outcome) ** 2
            rec["positive"][:, j] = (w @ (values > 0) - (outcome > 0)) ** 2
            rec["risk"][:, j] = (w @ (values <= -0.2) - (outcome <= -0.2)) ** 2
        hits[key] = rec
        ref = "fixed" if key == "day_fixed" else "forest"
        result["scores"][key] = {
            "vs": ref,
            "point": {k: float(v.mean()) for k, v in rec.items()},
            "sizes": {
                str(v): float(rec["crps"][:, j].mean())
                for j, v in enumerate(partition.SIZES)
            },
            "positive_means": int((rec["mean"] > 0).sum()),
            "delta": {
                k: delta(hits[ref][k], rec[k])
                for k in ("crps", "mse", "positive", "risk")
            }
            if ref != key
            else {},
        }
    return result


def archive(q, b):
    tapes, base = arrivals_fit.load()
    seq = tapes["late"]
    x = [r["x"] for r in base["late"]]
    prefixes = [[v for v in s if v[0] < 80] for s in seq]
    out = m.forecast(
        b,
        phase_check.load(),
        exposure_audit.frozen(),
        q,
        x,
        prefixes,
        exposure_fit.load()["late"],
    )
    path = HOME / "distribution/outcomes.json.gz"
    require(digest(path) == phase_check.ARCHIVE and len(seq) == 606, "Outcomes")
    doc = json.loads(gzip.decompress(path.read_bytes()))
    meta = doc["meta"]
    tags = {}
    require(
        meta == [[r["day"], tags.setdefault(r["g"], len(tags))] for r in base["late"]]
        and all(
            row[2][0] == r["net"]
            for row, r in zip(doc["states"], base["late"], strict=True)
        ),
        "Misalignment",
    )
    external = [int(any(t >= 85 and role == 0 for t, role in s)) for s in seq]
    require(external == [a["flow"][0] for a in base["late"]], "Demand alignment")
    stats = assess(
        b[0][0],
        out,
        meta,
        doc["states"],
        [phase_math.label(s) for s in seq],
        external,
        q,
        True,
    )
    require(
        abs(stats["brier_state"]["original"]["model"] - 0.47166357652245605) < 1.0e-10
        and abs(stats["demand"]["blend"]["model"] - 0.07738512) < 1.0e-7,
        "Changed control",
    )
    return stats, d.REPORT, digest(path)


def later(sample, q, b):
    path = d.OUT / sample / "demand.json"
    rec = read(path)
    parent = phase_design.OUT / sample / "inputs.json"
    inventory = exposure_design.OUT / sample / "inputs.json"
    p = read(parent)
    inv = read(inventory)
    require(
        rec["phase"] == inv["phase"] == digest(parent)
        and rec["inventory"] == digest(inventory)
        and rec["sample"] == sample == p["sample"]
        and rec["method"] == PIN,
        "Different conditions",
    )
    if sample != "smoke":
        require(
            p["slots"] == [read(d.PLAN, fit.PLAN)["future"][sample]], "Forecast period"
        )
    out = m.forecast(
        b,
        phase_check.load(),
        exposure_audit.frozen(),
        q,
        p["x"],
        p["seen"],
        inv["states"],
    )
    flow_fit.close(out[2].tolist(), rec["forecast"])
    stats = assess(
        b[0][0], out, p["meta"], p["states"], p["events"], rec["external"], q, False
    )
    stats["factory"] = p["factory"]
    return stats, d.OUT / sample / "report.json", digest(path)


def run(sample, verify, refit):
    q = model()
    if refit:
        require(sample == "record", "No updating")
        flow_fit.close(fit.make(), q)
    b = payoff_check.load()
    stats, filename, source = (
        archive(q, b) if sample == "record" else later(sample, q, b)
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
    for k in ("brier_state", "demand"):
        print(k, [(name, round(v["model"], 6)) for name, v in stats.get(k, {}).items()])
    for k, v in (stats.get("scores") or {}).items():
        print(
            k, *[round(v["point"][j], 7) for j in ("crps", "mse", "positive", "risk")]
        )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=("record", "first", "extra", "smoke"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--refit", action="store_true")
    a = parser.parse_args()
    with threadpool_limits(limits=1):
        run(a.sample, a.verify, a.refit)
