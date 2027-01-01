"""Age-15 external buy forecast. No information after the prefix enters scoring."""

from __future__ import annotations

import gzip
import json
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import arrivals_design as a
from . import arrivals_fit as base
from . import arrivals_math as ma
from . import first_flow_design as d
from . import flow_fit
from .sources import check_write

PLAN = "54d9434dd8fad67e6b1497ab6e58526f3526872a78d43713e432c91f04482e4d"
COUNTS = "e17791d5d259daf12fbaf507e536d14d26110713776511c5c37c9a939f1a092f"
START, BUY, END = 15, 20, 80
ARMS = ("base", "base_flow", "retained", "retained_flow")
LABELS = ("positive", "loss20")


def load():
    conf = read(d.RULE, PLAN)
    require(
        digest(d.EVIDENCE) == COUNTS
        and digest(d.f.MODEL) == conf["flow_estimates"]
        and digest(d.f.EVIDENCE) == conf["flow"]
        and conf["code"] == digest(d.__file__),
        "Study changed",
    )
    raw = json.loads(gzip.decompress(d.EVIDENCE.read_bytes()))
    seqs = raw["sequence"]
    require(
        raw["plan"] == PLAN
        and [len(seqs[k]) for k in ("old", "train", "test")] == [1077, 875, 615],
        "Cohort count",
    )
    rows = flow_fit.evidence()["data"]["15"]
    for phase in ("train", "test"):
        for r, seq in zip(rows[phase], seqs[phase], strict=True):
            require(
                r["y"]["buy"] == any(20 <= t < 80 and role == 0 for t, role in seq),
                "Outcome drift",
            )
    return seqs, rows


def learn(seq):
    x = ma.series(seq, 80)
    r = np.exp(-1 / np.asarray(a.SCALES))
    h = np.zeros((len(seq), 3, 3))
    out = []
    for t in range(END):
        if t >= START:
            block = np.zeros((len(seq), 5))
            block[:, np.searchsorted(d.BINS[1:], t, side="right")] = 1 / 60.0
            out.append(np.column_stack((block, h.reshape(len(seq), 9))))
        h = r * h + (1 - r) * x[:, t, :, None]
    design = np.vstack(out)
    y = x[:, START:].transpose(1, 0, 2).reshape(-1, 3)
    w = np.column_stack([base.solve(design, y[:, i])[0] for i in range(3)])
    beta = w[5:].reshape(3, 3, 3)
    return {
        "n": len(seq),
        "rate": (w[:5] / 60).tolist(),
        "beta": beta.tolist(),
        "radius": float(abs(np.linalg.eigvals(beta.sum(1))).max()),
    }


def inputs(model, prefixes):
    require(
        all(t < START for seq in prefixes for t, ch in seq),
        "Look-ahead in first 15 seconds",
    )
    counts = ma.series(prefixes, 80)[:, :START]
    time = np.repeat(np.asarray(model["rate"]), np.diff(d.BINS), axis=0)
    k = ma.kernel(model["beta"], 80)
    out = []
    for i in range(3):
        order = np.roll(np.arange(3), -i)
        b = ma.response(k[:, order][:, :, order], END - START, BUY - START)[
            :, np.argsort(order)
        ]
        bias = (time * b).sum()
        impacts = np.stack(
            [
                np.einsum("aij,aj->i", k[START - z - 1 : END - z - 1], b)
                for z in range(START)
            ]
        )
        out.append(-np.expm1(-(bias + np.einsum("nai,ai->n", counts, impacts))))
    values = np.column_stack(out)
    require(
        np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all(),
        "Bad flow probability",
    )
    return values


def prefixes(seqs):
    return [[r for r in seq if r[0] < 15] for seq in seqs]


def enhance(rows, signals, arm):
    require(arm in ARMS, "Bad risk arm")
    return [
        {**r, "x": r["x"] + (p.tolist() if arm.endswith("_flow") else [])}
        for r, p in zip(rows, signals, strict=True)
    ]


def external(model, rows, seqs):
    p = inputs(model["recent"], seqs)[:, 0]
    q = flow_fit.predict(model["demand"], rows) if rows else np.empty(0)
    return {"ridge": q, "process": p, "half": (p + q) * 0.5}


def freeze():
    rule = read(d.RULE, PLAN)
    seqs, samples = load()
    rows = samples["train"]
    require(
        len(rows) == 875 and all(r["day"] < "2026-12-28" for r in rows), "Training time"
    )
    prior = learn(seqs["old"])
    recent = learn(seqs["train"])
    current = read(d.f.MODEL)["params"]["15"]
    first = prefixes(seqs["train"])
    signals = inputs(prior, first)
    baseline = current["buy"]["base"]
    result = {"recent": recent, "prior": prior, "demand": baseline}
    estimates = external(result, rows, first)
    result["threshold"] = {
        k: float(np.quantile(v, 0.9, method="higher")) for k, v in estimates.items()
    }
    terms = {}
    for task in LABELS:
        terms[task] = {}
        for arm in ARMS:
            orig = arm.removesuffix("_flow")
            data = enhance(rows, signals, arm)
            use = [r for r in data if r["y"][task] is not None]
            schema = current[task][orig]["schema"]["columns"]
            params = flow_fit.fit(use, task, schema)
            if arm == orig:
                flow_fit.close(params, current[task][orig])
            terms[task][arm] = params
    result["params"] = terms
    stamp = read(d.MODEL)["time_ns"] if d.MODEL.exists() else time.time_ns()
    require(rule["time_ns"] <= stamp < rule["future"]["start"] * 10**9, "Late weights")
    return {
        "time_ns": stamp,
        "code": digest(__file__),
        "engine": digest(ma.__file__),
        "logistic": digest(flow_fit.__file__),
        "solver": digest(base.__file__),
        "inputs": COUNTS,
        "plan": PLAN,
        "model": result,
        "promotion": False,
        "execution_allowed": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    with threadpool_limits(limits=1):
        output = freeze()
    print(
        check_write(d.MODEL, encode(output, pretty=True)), output["model"]["threshold"]
    )
    print([output["model"][k]["radius"] for k in ("prior", "recent")])
