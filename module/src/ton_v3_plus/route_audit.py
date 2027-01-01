"""Age-80 path to positive simulated cash. No rebuilding after a prospective cutoff."""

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
    cash_report,
    demand_check,
    flow_fit,
    partition,
    payoff_check,
    phase_check,
)
from . import route_core as core
from . import route_design as d
from . import route_fit as fit
from .sources import HOME, check_write

PIN = "663ece26914fa09a658adcaef2aa0db5880d27d8a4e48e31b1f85118adab766e"


def frozen(refit):
    plan = fit.spec()
    model = read(d.FREEZE, PIN)
    require(
        model["code"] == digest(fit.__file__)
        and model["engine"] == digest(core.__file__)
        and model["recursion"] == digest(fit.arrivals_view.__file__)
        and model["forest"] == digest(core.distribution.__file__)
        and model["plan"] == fit.PLAN
        and not model["promotion"]
        and not model["execution_allowed"]
        and plan["time_ns"] <= model["time_ns"] < plan["future"]["start"] * 10**9,
        "Changed route",
    )
    if refit:
        flow_fit.close(fit.make(), model)
    return model, plan


def history():
    recordings, splits = arrivals_fit.load()
    rows = splits["late"]
    x = [q["x"] for q in rows]
    seq = [[v for v in s if v[0] < 80] for s in recordings["late"]]
    match = flow_fit.evidence()["data"]["80"]["test"]
    times = []
    groups = {}
    meta = []
    for a, b in zip(match, rows, strict=True):
        require(
            a["x"] == b["x"] and a["day"] == b["day"] and a["net"] == b["net"],
            "Unknown time",
        )
        times.append(a["t0"])
        meta.append([b["day"], groups.setdefault(b["g"], len(groups))])
    src = HOME / "distribution/outcomes.json.gz"
    require(digest(src) == phase_check.ARCHIVE and len(meta) == 606, "Changed outcomes")
    raw = json.loads(gzip.decompress(src.read_bytes()))
    require(
        raw["meta"] == meta
        and all(
            r["net"] == b[2][0]
            and all(
                r["grid"][j] == [(mask >> bit) & 1 for bit in range(6)]
                for j, (_, mask) in enumerate(b)
            )
            for r, b in zip(rows, raw["states"], strict=True)
        ),
        "Label identity",
    )
    return (
        x,
        seq,
        meta,
        raw["states"],
        np.asarray(times) // 21600,
        digest(src),
        len(meta),
    )


def later(sample, plan):
    src = phase_check.d.OUT / sample / "inputs.json"
    rec = read(src)
    if sample != "smoke":
        parent = HOME / (
            "forward/after.json" if sample == "first" else "extension_hour/after.json"
        )
        require(
            rec["parent"] == digest(parent)
            and rec["slots"] == [plan["future"][sample]],
            "Cohort mismatch",
        )
    require(
        rec["method"] == phase_check.PIN
        and rec["sample"] == sample
        and not rec["execution_allowed"],
        "Source mismatch",
    )
    return (
        rec["x"],
        rec["seen"],
        rec["meta"],
        rec["states"],
        None,
        digest(src),
        rec["factory"],
    )


def predictions(op, bundle, x, seen):
    require(len(x) == len(seen), "Input alignment")
    model = bundle[0][0]
    control = bundle[1][0]
    results = [
        core.all_arms(op, model, control, v, seq)
        for v, seq in zip(x, seen, strict=True)
    ]
    return np.asarray(results, float).reshape(len(x), 4, len(d.ARMS))


def summarize(p, thresholds, y, net, unknown, miss, meta, blocks):
    require(
        len(y) == len(meta) == len(net) == len(p)
        and len(p) > 0
        and p.shape[1] == len(d.ARMS),
        "Shape",
    )
    group = np.array([v[1] for v in meta])
    days = np.array([v[0] for v in meta])
    _, issuer = np.unique(group, return_inverse=True)
    w = np.ones(len(y))
    losses = (p - y[:, None]) ** 2
    delta = losses - losses[:, 0, None]
    changed = ((1 - p) ** 2 - (1 - p[:, 0, None]) ** 2) - delta
    ci = cash_report.ci95(delta, w, group) if blocks is not None else None
    clock = cash_report.ci95(delta, w, blocks) if blocks is not None else None
    out = {
        "n": len(y),
        "observed": float(y.mean()),
        "positive": int(y.sum()),
        "writeoff": int(unknown.sum()),
        "miss": int(miss.sum()),
        "issuers": len(set(group)),
        "arms": {},
    }
    base = losses[:, 0].mean()
    for j, key in enumerate(d.ARMS):
        pred = p[:, j]
        err = losses[:, j].mean()
        values = delta[:, j]
        clipped = np.clip(pred, 1.0e-12, 1 - 1.0e-12)
        rate = float(pred.mean())
        best_fit = float(np.mean(((pred - rate) - (y - y.mean())) ** 2))
        costs = np.bincount(issuer, weights=values)
        keep = ~np.isin(issuer, np.argsort(costs, kind="stable")[:10])
        omit = (
            [float(values[days != day].mean()) for day in sorted(set(days))]
            if len(set(days)) > 1
            else []
        )
        # Extreme Brier difference if each unresolved case proved a win instead.
        flips = changed[unknown, j]
        take = pred >= thresholds[j]
        high = {
            "n": int(take.sum()),
            "cut": float(thresholds[j]),
            "positive": int(y[take].sum()),
            "miss": int(miss[take].sum()),
            "writeoff": int(unknown[take].sum()),
            "mean_net_ton": float(net[take].mean()) if take.any() else None,
        }
        out["arms"][key] = {
            "brier": float(err),
            "rate": rate,
            "ap": demand_check.precision(y, pred),
            "mean_shift_oracle": best_fit,
            "bias_squared": float((rate - y.mean()) ** 2),
            "logloss": float(
                np.mean(-y * np.log(clipped) - (1 - y) * np.log1p(-clipped))
            ),
            "change_pct": float(100 * (err / base - 1)) if base > 0 else None,
            "delta": float(values.mean()),
            "issuer_ci95": ci[j] if ci else None,
            "block_ci95": clock[j] if clock else None,
            "omit_one_day": [min(omit), max(omit)] if omit else None,
            "drop_best_ten_delta": float(values[keep].mean()) if keep.any() else None,
            "equal_issuer_delta": float(np.mean(costs / np.bincount(issuer))),
            "unknown_delta_range": [
                float(values.mean() + f(flips, 0).sum() / len(y))
                for f in (np.minimum, np.maximum)
            ],
            "upper": high,
        }
    return out


def evaluate(model, x, seq, meta, states, blocks):
    prediction = predictions(model["op"], payoff_check.load(), x, seq)
    require(len(meta) == len(prediction) == len(states), "Output alignment")
    out = {"n": len(meta), "by_nanoton": {}}
    if not len(meta):
        return out
    for j, k in enumerate(partition.SIZES):
        net = np.array([u[j][0] for u in states], float) / 1e9
        flags = np.array([u[j][1] for u in states], int)
        truth = (net > 0).astype(float)
        unknown = (flags & 8) != 0
        miss = (flags & 16) != 0
        require(
            np.array_equal(flags & 1, truth)
            and not (unknown & miss).any()
            and not ((unknown | miss) & (net > 0)).any(),
            "Label mismatch",
        )
        out["by_nanoton"][str(k)] = summarize(
            prediction[:, j], model["cuts"][j], truth, net, unknown, miss, meta, blocks
        )
    return out


def run(sample, verify, refit):
    require(not refit or (verify and sample == "record"), "No retraining on future")
    model, plan = frozen(refit)
    x, seq, meta, states, blocks, src, total = (
        history() if sample == "record" else later(sample, plan)
    )
    metrics = evaluate(model, x, seq, meta, states, blocks)
    rec = {
        "sample": sample,
        "total": total,
        "metrics": metrics,
        "model": PIN,
        "code": digest(__file__),
        "inputs": src,
        "promotion": False,
        "execution_allowed": False,
    }
    out = d.REPORT if sample == "record" else d.OUT / (sample + ".json")
    if verify:
        flow_fit.close(rec, read(out))
        print("verified", digest(out))
    else:
        print(check_write(out, encode(rec, pretty=True)))
    for k, item in metrics["by_nanoton"].items():
        print(
            k,
            item["positive"],
            [(a, round(v["brier"], 7)) for a, v in item["arms"].items()],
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
