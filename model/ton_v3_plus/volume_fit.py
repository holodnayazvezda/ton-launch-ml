"""One immutable size-dependent forecasting experiment on 847 old launches."""

from __future__ import annotations

import gzip
import json
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import second
from . import volume_design as d
from . import volume_math as m
from .sources import check_write

PLAN = "8db27e1d2cdabbf4feaa446fa1a2fbb43a81ccb600380e14fb99b0c9d4207b55"
SAMPLE = "e52b9b2aa996e7e002f4927123e60bdb2d272e4b2c7dc7a6148898939741cec4"
ARMS = ("direct", "pooled", "volume", "half", "pooled_buy", "volume_buy")


def load(training):
    plan = read(d.PLAN, PLAN)
    require(
        plan["code"] == digest(d.__file__)
        and digest(d.SAMPLE) == SAMPLE
        and plan["earlier"] == d.arrivals_audit.PIN
        and plan["labels"] == d.reserve_audit.PIN,
        "Study integrity",
    )
    a = json.loads(gzip.decompress(d.SAMPLE.read_bytes()))
    require(
        a["engine"] == digest(d.grid.__file__)
        and a["plan"] == PLAN
        and a["baseline"] == d.arrivals_fit.COUNTS,
        "Input provenance",
    )
    seqs, splits = d.arrivals_fit.load()
    key = "recent" if training else "late"
    rows = d.reserve_fit.input_rows()[0 if training else 1]
    obs = seqs[key]
    marks = a["data"]["train" if training else "test"]
    require(
        len(rows) == len(obs) == len(marks) == (847 if training else 606),
        "Wrong cohort sizes",
    )
    for r, case in zip(rows, splits[key], strict=True):
        require(
            r["x"] == case["x"]
            and r["day"] == case["day"]
            and (r["day"] < "2026-12-28") == training,
            "Frozen sample drift",
        )
    if not training:
        obs = [[e for e in seq if e[0] < 80] for seq in obs]
    return rows, obs, marks


def forecast(weights, xs, prefix, volumes, *, interval=False):
    require(len(prefix) == len(volumes) == len(xs), "Unpaired prefixes")
    types = [m.typed(s, a, 80) for s, a in zip(prefix, volumes, strict=True)]
    direct = d.reserve_audit.verify()["params"]["independent"][3]
    pred = {"direct": np.array([second.probability(direct, x) for x in xs])}
    diagnostics = {}
    for name in ("pooled", "volume"):
        prior = (
            d.arrivals_audit.weights()["params"]
            if name == "pooled"
            else weights["params"]
        )
        kernel = m.Kernel.load(prior)
        exposure = kernel.exposures(prefix if name == "pooled" else types)
        pred[name + "_buy"] = kernel.external(exposure)
        value, err = kernel.cdf(exposure, weights["laws"][name]["nearest"])
        pred[name] = value
        diagnostics[name + "_aliasing"] = err
        if interval:
            for mode in ("floor", "ceil"):
                v, e = kernel.cdf(exposure, weights["laws"][name][mode])
                diagnostics[name + "_" + mode] = np.clip(
                    v - e if mode == "floor" else v + e, 0, 1
                )
                diagnostics[name + "_" + mode + "_aliasing"] = e
            require(
                (diagnostics[name + "_floor"] <= pred[name] + err + 1e-10).all()
                and (diagnostics[name + "_ceil"] >= pred[name] - err - 1e-10).all(),
                "Rounding order",
            )
    pred["half"] = (pred["volume"] + pred["direct"]) / 2
    require(
        all(
            v.shape == (len(prefix),)
            and np.isfinite(v).all()
            and (v >= 0).all()
            and (v <= 1).all()
            for v in pred.values()
        )
        and set(pred) == set(ARMS),
        "Score shape",
    )
    return pred, diagnostics


def freeze():
    rule = read(d.PLAN, PLAN)
    rows, seqs, marks = load(True)
    typed = [m.typed(seq, v, 245) for seq, v in zip(seqs, marks, strict=True)]
    require(
        sum(len(s) for s in typed) == 9849
        and all(r["label"] is not None for r in rows),
        "Training coverage",
    )
    params = m.learn(typed)
    law = {
        key: {mode: m.laws(x, marks, n, mode) for mode in ("floor", "nearest", "ceil")}
        for key, x, n in (("pooled", seqs, 3), ("volume", typed, 6))
    }
    md = {"params": params, "laws": law}
    prefix = [[e for e in seq if e[0] < 80] for seq in seqs]
    vols = [
        [h, values[: len(seq)]] for seq, (h, values) in zip(prefix, marks, strict=True)
    ]
    p, diag = forecast(md, [r["x"] for r in rows], prefix, vols)
    md["threshold"] = {
        k: float(np.quantile(v, 0.90, method="higher")) for k, v in p.items()
    }
    when = read(d.MODEL)["time_ns"] if d.MODEL.exists() else time.time_ns()
    require(
        rule["time_ns"] <= when < rule["future"]["start"] * 10**9, "Late volume fit"
    )
    return {
        "plan": PLAN,
        "time_ns": when,
        "input": SAMPLE,
        "code": digest(__file__),
        "numeric": digest(m.__file__),
        "model": md,
        "aliasing": {k: float(v.max()) for k, v in diag.items()},
        "promotion": False,
        "execution_allowed": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    with threadpool_limits(limits=1):
        output = freeze()
    print(check_write(d.MODEL, encode(output, pretty=True)), output["aliasing"])
    print(output["model"]["params"]["radius"], output["model"]["params"]["fit"])
    print(output["model"]["threshold"])
