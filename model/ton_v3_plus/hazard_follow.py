"""Evaluate the frozen loss correction on sealed cohorts, independently per hour."""

from __future__ import annotations

import argparse
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import cash_report, flow_fit, support_follow
from . import hazard_design as d
from . import hazard_math as h
from . import hazard_study as s
from .sources import check_write

PIN = "b389c89dbce494312574ecb82f93ac889861c044c07543a6b82ab027870d7989"


def phase(sample):
    spec = s.spec()
    model = read(d.MODEL, PIN)
    require(
        model["code"] == digest(s.__file__)
        and model["engine"] == digest(h.__file__)
        and model["design"] == s.PLAN
        and not model["promotion"]
        and model["time_ns"] < spec["future"]["start"] * 10**9,
        "Wrong frozen model",
    )
    source = support_follow.d.OUT / sample
    a = read(source / "inputs.json")
    b = read(source / "report.json")
    flow_fit.close(support_follow.replay(sample), b)
    group, slots, _ = support_follow.phase(sample)
    require(
        a["slots"] == slots
        and (sample == "smoke" or slots == [spec["future"][sample]]),
        "Wrong clock",
    )
    states = dict(zip(a["ids"], a["states"], strict=True))
    g, _, _ = cash_report.load(group, False)
    use = np.isin(g["id"], list(states))
    subset = {k: x[use] for k, x in g.items()}
    if sample != "smoke":
        require(np.all(subset["t"] > model["time_ns"] // 10**9), "Vintage violation")
    f = h.design(subset, [states[i] for i in subset["id"]])
    p = h.predict(f, model["model"], slice(None))
    result = s.evaluate(subset, f, p, subset["truth"], past=False)
    require(result["all"]["n"] == b["metrics"]["all"]["n"], "Lost cases")
    return {
        "model": PIN,
        "input": digest(source / "inputs.json"),
        "support": digest(source / "report.json"),
        "code": digest(__file__),
        "total": len(states),
        "metrics": result,
        "sample": sample,
        "execution_allowed": False,
        "promotion": False,
    }


def run(sample, verify):
    record = phase(sample)
    out = d.OUT / (sample + ".json")
    if verify:
        flow_fit.close(record, read(out))
        print("verified", digest(out))
    else:
        print(check_write(out, encode(record, pretty=True)))
    a = record["metrics"]["all"]
    print(
        sample,
        record["total"],
        a["n"],
        a.get("violations"),
        [q["brier"] for q in a.get("arms", {}).values()],
    )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("sample", choices=("first", "extra", "smoke"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.sample, args.verify)
