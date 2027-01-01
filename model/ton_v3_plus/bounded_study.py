"""One locked orthogonal projection. It only changes a conditional scenario."""

import argparse
import gzip
import json
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import (
    anchor_follow,
    anchor_study,
    anchor_view,
    cash_curve,
    cash_data,
    cash_report,
    flow_fit,
    law_study,
    partition,
    resolution,
    support_bound,
    support_calc,
    support_follow,
)
from . import bounded_design as d
from . import bounded_math as m
from .sources import HOME, check_write

PLAN = "0acb0218438cc9dcf802616ae9b5e99c1ca193f5dcea26f2db9673a69359b555"


def lock(write=False):
    a, z, data, code = anchor_study.lock(True)
    spec = read(d.PLAN, PLAN)
    model = read(d.FREEZE) if d.FREEZE.exists() else None
    ns = time.time_ns() if model is None else model["time_ns"]
    require(
        spec["code"] == digest(d.__file__)
        and spec["depth"] == code == anchor_follow.PIN
        and spec["archive"] == anchor_view.RESULT
        and spec["arms"] == list(d.ARMS)
        and spec["fields"] == list(d.FIELDS)
        and spec["snapshot"] == support_follow.PIN
        and spec["floor"] == digest(support_bound.__file__)
        and spec["projection"] == digest(support_calc.__file__)
        and spec["future"] == a["future"]
        and spec["cutoff"] == a["cutoff"]
        and spec["time_ns"] <= ns < spec["future"]["start"] * 10**9,
        "Updated model or window",
    )
    receipt = {
        "time_ns": ns,
        "code": digest(__file__),
        "engine": digest(m.__file__),
        "design": PLAN,
        "execution_allowed": False,
        "promotion": False,
    }
    if write:
        print(check_write(d.FREEZE, encode(receipt, pretty=True)), flush=True)
    else:
        require(receipt == model, "Operator mismatch")
    return spec, z, data, receipt


def rolling(z, states):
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
        == read(cash_data.OUT / "design.json", cash_curve.PLAN)["source"],
        "Rolling heads",
    )
    with np.load(source, allow_pickle=False) as archive:
        risk = archive["reference"][1]
        plus = archive["promoted"][4]
    cut = ds.rowcut
    arrays = (
        np.full((len(cut), len(d.ARMS), len(d.FIELDS)), np.nan),
        np.zeros(len(cut), bool),
        np.zeros(len(cut), bool),
    )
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
                "net": min(int(ds.pnl[i]), partition.SIZES[z.j[i]]),
            }
            for i in ids
        ]
        result = m.evaluate(rows, states["states"], law_study.pools(z, states, int(t)))
        for output, src in zip(arrays, result, strict=True):
            output[ids] = src
        if (index + 1) % 40 == 0:
            print("bounded15", index + 1, flush=True)
    require(np.isfinite(arrays[0]).all(), "Coverage")
    return m.summary(g, arrays)


def validate(result, base):
    for k, item in result.items():
        ref = base[k]
        require(item["n"] == ref["n"] and item["profiles"] == ref["profiles"], "Cases")
        if not item["n"]:
            continue
        for now, old in (("depth", "depth_mean"), ("cash", "base")):
            for field in ("crps", "mse", "mean", "cover"):
                require(
                    abs(item["arms"][now][field] - ref["arms"][old]["point"][field])
                    < 1e-10,
                    "Drift",
                )


def record(z, states, pools):
    g, _, _ = cash_report.load("late", False)
    results = {}
    for name, rows in zip(("late", "corrected"), resolution.late_rows(), strict=True):
        results[name] = m.summary(g, m.evaluate(rows, states["late"], pools))
    results["rolling"] = rolling(z, states)
    base = anchor_view.report()
    for name, item in results.items():
        validate(item, base[name])
    return results


def future(sample, spec, receipt, pools):
    group, slots, parent = support_follow.phase(sample)
    source = support_follow.d.OUT / sample / "inputs.json"
    a = read(source)
    raw = cash_data.OUT / (group + ".json.gz")
    previous = anchor_study.d.OUT / (sample + ".json")
    b = read(previous)
    require(
        a["slots"] == slots
        and a["parent"] == digest(parent)
        and a["time"] == support_follow.PIN
        and a["sample"] == sample
        and b["model"] == anchor_follow.PIN
        and b["inputs"] == digest(source)
        and digest(raw) == a["cash"],
        "Changed evidence",
    )
    states = dict(zip(a["ids"], a["states"], strict=True))
    g, _, _ = cash_report.load(group, False)
    mask = np.isin(g["id"], list(states))
    subset = {k: x[mask] for k, x in g.items()}
    if sample != "smoke":
        require(
            slots == [spec["future"][sample]]
            and np.all(subset["t"] > receipt["time_ns"] // 10**9),
            "Clock",
        )
    rows = [
        r
        for r in json.loads(gzip.decompress(raw.read_bytes()))["rows"]
        if r["id"] in states
    ]
    result = m.summary(subset, m.evaluate(rows, states, pools))
    if result["all"]["n"]:
        validate(result, b["metrics"])
    else:
        require(not b["metrics"]["all"]["n"], "Lost cases")
    return {
        "sample": sample,
        "parent": digest(previous),
        "total": len(states),
        "metrics": result,
    }


def run(sample, verify):
    spec, z, states, receipt = lock(sample == "lock")
    if sample == "lock":
        return
    pools = law_study.pools(z, states, spec["cutoff"])
    doc = {"model": digest(d.FREEZE), "execution_allowed": False, "promotion": False}
    if sample == "record":
        doc.update(record(z, states, pools))
        out = d.REPORT
    else:
        doc.update(future(sample, spec, receipt, pools))
        out = d.OUT / (sample + ".json")
    if verify:
        flow_fit.close(doc, read(out))
        print("verified", digest(out))
    else:
        print(check_write(out, encode(doc, pretty=True)))
    for k in ("rolling", "late", "corrected", "metrics"):
        if k in doc:
            q = doc[k]["all"]
            print(
                k,
                q["n"],
                [
                    (v["invalid_profiles"], round(v["crps"], 8))
                    for v in q.get("arms", {}).values()
                ],
            )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("sample", choices=("lock", "record", "first", "extra", "smoke"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    require(not (args.sample == "lock" and args.verify), "No writing while verifying")
    with threadpool_limits(limits=1):
        run(args.sample, args.verify)
