"""Paired, four-size economic outcomes for transferred trade intensities."""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import arrival_link as link
from . import arrival_link_design as d
from . import (
    arrivals_audit,
    arrivals_fit,
    arrivals_math,
    demand_check,
    flow_fit,
    partition,
)
from .sources import check_write

PIN = "e33298d53c424fe17e426a01aee2780d941d4d3c772591c14f96bda8c997afce"


def assess(model, rows, seqs, train, *, historic):
    require(len(rows) == len(seqs), "Mismatched cohort")
    ix = [
        i for i, r in enumerate(rows) if None not in r["grid"] and r["net"] is not None
    ]
    result = {"eligible": len(rows), "valid": len(ix), "ignored": len(rows) - len(ix)}
    if not ix:
        return result
    batch = [rows[i] for i in ix]
    features = [r["x"] for r in batch]
    p = link.inputs(model["process"], [seqs[i] for i in ix])
    estimated = {
        k: link.predict(params, features, p, k) for k, params in model["terms"].items()
    }
    reference = estimated["base"]
    y = np.array([r["grid"] for r in batch], float)
    require(
        y.shape == reference.shape and np.isin(y, [0.0, 1.0]).all(), "Unobserved status"
    )
    result["control_error"] = link.compare_old(features, reference)
    if historic:
        require(len(ix) == 606 and y[:, 2, 0].sum() == 12, "Unrecognized cohort")
    original = (reference - y) ** 2
    top = reference[:, 2, 0] >= model["q90"]["base"]
    view = demand_check.Compare(batch, historic, {r["g"] for r in train})
    target = y[:, 2, 0]

    def relative(new, old):
        a = view.compare(new, old)
        diff = new - old
        benefit = np.bincount(view.index, weights=diff)
        kept = ~np.isin(view.index, np.argsort(benefit, kind="stable")[:10])
        a["drop_best_10_delta"] = demand_check.avg(diff[kept])
        a["equal_issuer_delta"] = float((benefit / view.counts).mean())
        return a

    out = {}
    for arm, q in estimated.items():
        score = (q - y) ** 2
        selected = q[:, 2, 0] >= model["q90"][arm]
        out[arm] = {
            "positive": relative(score[:, :, 0].mean(1), original[:, :, 0].mean(1)),
            "joint": relative(score.mean((1, 2)), original.mean((1, 2))),
            "by_event": {
                name: relative(score[:, :, i].mean(1), original[:, :, i].mean(1))
                for i, name in enumerate(partition.FIELDS)
            },
            "oneton": {
                name: relative(score[:, 2, i], original[:, 2, i])
                for i, name in enumerate(partition.FIELDS)
            },
            "ap_oneton": demand_check.precision(target, np.round(q[:, 2, 0], 12)),
            "old_top_brier": demand_check.avg(score[top, 2, 0]),
            "threshold": model["q90"][arm],
            "high": demand_check.group(batch, target, q[:, 2, 0], selected),
            "rest": demand_check.group(batch, target, q[:, 2, 0], ~selected),
        }
    result["arms"] = out
    return result


def evaluate(group, refit):
    rule = read(d.RULE, link.PLAN)
    model = read(d.MODEL, PIN)
    require(
        model["code"] == digest(link.__file__)
        and model["plan"] == link.PLAN
        and model["solver"] == digest(arrivals_fit.__file__)
        and model["engine"] == digest(arrivals_math.__file__)
        and model["logistic"] == digest(flow_fit.__file__)
        and model["time_ns"] < rule["future"]["start"] * 10**9
        and not model["promotion"]
        and not model["execution_allowed"],
        "Linkage drift",
    )
    if refit:
        require(group == "record", "No refitting outside history")
        flow_fit.close(link.freeze(), model)
    tapes, samples = arrivals_fit.load()
    if group == "record":
        path = d.REPORT
        fingerprint = arrivals_fit.COUNTS
        rows = samples["late"]
        seqs = [arrivals_audit.prefix_only(seq) for seq in tapes["late"]]
    else:
        suffix = "smoke" if group == "smoke" else "post"
        path = d.OUT / ("future.json" if group == "future" else "smoke/report.json")
        raw = arrivals_fit.d.OUT / suffix / "prefixes.json.gz"
        parent = d.m.OUT / suffix / "rows.json.gz"
        q = json.loads(gzip.decompress(raw.read_bytes()))
        fingerprint = digest(raw)
        labels = json.loads(gzip.decompress(parent.read_bytes()))
        require(
            q["fit"] == arrivals_audit.PIN
            and q["sample"] == group == labels["sample"]
            and q["demand"] == digest(parent)
            and q["slots"] == labels["slots"]
            and (group == "smoke" or q["slots"] == rule["future"]["slots"]),
            "Changed future cohort",
        )
        rows = labels["rows"]
        seqs = q["prefixes"]
    result = assess(model, rows, seqs, samples["recent"], historic=group == "record")
    return path, {
        "fit": PIN,
        "code": digest(__file__),
        "sample": group,
        "input": fingerprint,
        "metrics": result,
        "execution_allowed": False,
        "promotion": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=("record", "future", "smoke"))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        output, report = evaluate(args.sample, args.refit)
    if args.verify:
        flow_fit.close(report, read(output))
        print("verified", digest(output))
    else:
        print(check_write(output, encode(report, pretty=True)))
    for k, item in report["metrics"].get("arms", {}).items():
        a, b = item["positive"], item["joint"]
        h = item["high"]
        print(
            k,
            a["model"],
            a["reduction_pct"],
            b["reduction_pct"],
            h["n"],
            h["hits"],
            h["simulated_mean_ton"],
        )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    main()
