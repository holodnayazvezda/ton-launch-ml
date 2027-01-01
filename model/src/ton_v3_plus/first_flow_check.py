"""Paired, fee-specific +15 comparisons. No result can change the decision."""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import demand_check, flow_fit, retention_design, retention_study
from . import first_flow as s
from . import first_flow_design as d
from .sources import check_write

PIN = "0d5431a68b9b3ffb66cc2121bcac9f372711dd3e59edfd1a5b41c8a172140c4c"


def weights():
    frozen = read(d.MODEL, PIN)
    conf = read(d.RULE, s.PLAN)
    require(
        frozen["inputs"] == s.COUNTS
        and frozen["code"] == digest(s.__file__)
        and frozen["engine"] == digest(s.ma.__file__)
        and frozen["solver"] == digest(s.base.__file__)
        and frozen["logistic"] == digest(flow_fit.__file__)
        and frozen["plan"] == s.PLAN
        and conf["time_ns"] <= frozen["time_ns"] < conf["future"]["start"] * 10**9
        and not frozen["promotion"]
        and not frozen["execution_allowed"],
        "Altered +15 fit",
    )
    return frozen


def scores(table, y, p, reference):
    old = (reference - y) ** 2
    new = (p - y) ** 2
    comp = table.compare(new, old)
    delta = new - old
    impact = np.bincount(table.index, weights=delta)
    keep = ~np.isin(table.index, np.argsort(impact, kind="stable")[:10])
    safe = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "paired": comp,
        "equal_issuer_delta": float(np.mean(impact / table.counts)),
        "drop_10_delta": demand_check.avg(delta[keep]),
        "predicted": float(p.mean()),
        "actual": float(y.mean()),
        "ap": demand_check.precision(y, np.round(p, 12)),
        "log_loss": float(-np.mean(y * np.log(safe) + (1 - y) * np.log1p(-safe))),
    }


def assess(rows, p, threshold, training=None):
    if not rows:
        return {"n": 0}
    archived = training is not None
    y = np.asarray([r["y"]["buy"] for r in rows], float)
    require(
        set(y) <= {0.0, 1.0} and all(len(v) == len(y) for v in p.values()),
        "Bad buy event",
    )
    table = demand_check.Compare(rows, archived, training or set())
    metric = {}
    for arm, a in p.items():
        out = scores(table, y, a, p["ridge"])
        if not archived:
            for field in (
                "prior_creator_n",
                "prior_creator_delta",
                "unseen_creator_delta",
            ):
                del out["paired"][field]
        q = threshold[arm]
        selected = a >= q
        high = {"cut": q, "n": int(selected.sum()), "hits": int(y[selected].sum())}
        if archived:
            net = [
                r["net"] / 1e9
                for r, b in zip(rows, selected, strict=True)
                if b and r["net"] is not None
            ]
            high.update(
                cash_n=len(net),
                positive=int(sum(v > 0 for v in net)),
                loss20=int(sum(v <= -0.2 for v in net)),
                net_mean=demand_check.avg(net),
            )
        out["high"] = high
        metric[arm] = out
    return {"n": len(rows), "hits": int(y.sum()), "models": metric}


def risk(md, rows, prefixes, known):
    old = s.inputs(md["prior"], prefixes)
    matched = retention_study.link()
    pairs = read(retention_design.INDEX, retention_study.INDEX)["matches"]
    ix = np.asarray([i for i, k in pairs])
    require(
        all(rows[i] == r[0] for i, r in zip(ix, matched, strict=True)),
        "Unpaired sample",
    )
    compare = demand_check.Compare([r[0] for r in matched], True, known)
    out = {}
    for task in s.LABELS:
        metric = {}
        select = np.array([r["y"][task] is not None for r in rows], bool)
        valid = [r for r, z in zip(rows, select, strict=True) if z]
        y = np.array([r["y"][task] for r in valid], float)
        table = demand_check.Compare(valid, True, known)
        pred = {
            arm: flow_fit.predict(md["params"][task][arm], s.enhance(rows, old, arm))
            for arm in s.ARMS
        }
        metric["complete"] = {
            "n": len(y),
            "hits": int(y.sum()),
            "models": {
                k: scores(table, y, p[select], pred[k.removesuffix("_flow")][select])
                for k, p in pred.items()
            },
        }
        is_risk = task == "loss20"
        reference = "risk" if is_risk else "plus"
        candidates = {k: p[ix] for k, p in pred.items()}
        for name in ("risk",) if is_risk else ("v3", "plus"):
            candidates[name] = np.array([r[1][name] for r in matched], float)
        for group, index in (("current", 1), ("corrected", 2)):
            net = np.array([r[index]["net"] for r in matched])
            actual = (net <= -200_000_000 if is_risk else net > 0).astype(float)
            if index == 1:
                require(
                    np.array_equal(actual, [rows[i]["y"][task] for i in ix]),
                    "Inconsistent realized values",
                )
            metric[group] = {
                "n": len(net),
                "hits": int(actual.sum()),
                "reference": reference,
                "models": {
                    k: scores(compare, actual, p, candidates[reference])
                    for k, p in candidates.items()
                },
            }
        out[task] = metric
    return out


def evaluate(sample, refit):
    frozen = weights()
    if refit:
        require(sample == "record", "Historical refit only")
        flow_fit.close(frozen, s.freeze())
    model = frozen["model"]
    historical = sample == "record"
    known = None
    if historical:
        seqs, t = s.load()
        rows = t["test"]
        seq = s.prefixes(seqs["test"])
        known = {r["g"] for r in t["train"]}
        inputs = s.COUNTS
        output = d.REPORT
    else:
        suffix = "smoke" if sample == "smoke" else "post"
        parent = d.OUT / suffix / "records.json.gz"
        inputs = digest(parent)
        raw = json.loads(gzip.decompress(parent.read_bytes()))
        require(
            raw["fit"] == PIN
            and raw["sample"] == sample
            and raw["protocol"] == s.PLAN
            and (
                sample == "smoke"
                or raw["slots"] == read(d.RULE, s.PLAN)["future"]["slots"]
            ),
            "Wrong slots or forecast",
        )
        rows = raw["rows"]
        seq = raw["prefixes"]
        output = d.OUT / ("future.json" if sample == "future" else "smoke/report.json")
    require(len(rows) == len(seq), "Size mismatch")
    p = s.external(model, rows, seq)
    if not historical:
        flow_fit.close({k: v.tolist() for k, v in p.items()}, raw["forecast"])
    result = {
        "fit": PIN,
        "code": digest(__file__),
        "sample": sample,
        "inputs": inputs,
        "buy": assess(rows, p, model["threshold"], known),
        "promotion": False,
        "execution_allowed": False,
    }
    if historical:
        result["secondary"] = risk(model, rows, seq, known)
    return output, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=("record", "future", "smoke"))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        output, res = evaluate(args.sample, args.refit)
    if args.verify:
        flow_fit.close(res, read(output))
        print("verified", digest(output))
    else:
        print(check_write(output, encode(res, pretty=True)))
    for task, rec in [
        ("buy", res["buy"]),
        *((k, v["complete"]) for k, v in res.get("secondary", {}).items()),
    ]:
        print(task, rec["n"], rec.get("hits"))
        for k, r in rec.get("models", {}).items():
            a = r["paired"]
            print(k, round(a["model"], 7), a["reduction_pct"], a["ci95"], r["ap"])


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    main()
