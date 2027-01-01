"""Paired error of volume-dependent arrivals against fixed earlier forecasts."""

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import demand_check, first_flow_check, flow_fit
from . import volume_design as d
from . import volume_fit as v
from .sources import HOME, check_write

PIN = "49690be1d804af70073211b3dae7496e5e602adb8f3fd04ee4115dd29508ed50"


def model():
    frozen = read(d.MODEL, PIN)
    rule = read(d.PLAN, v.PLAN)
    require(
        frozen["input"] == v.SAMPLE
        and frozen["code"] == digest(v.__file__)
        and frozen["numeric"] == digest(v.m.__file__)
        and frozen["plan"] == v.PLAN
        and rule["time_ns"] <= frozen["time_ns"] < rule["future"]["start"] * 10**9
        and not frozen["promotion"]
        and not frozen["execution_allowed"],
        "Frozen volume model changed",
    )
    return frozen


def blocks(times):
    q = np.asarray(times) // 21600
    return demand_check.Compare(
        [{"day": str(t // 4), "g": int(t)} for t in q], True, set()
    )


def summarize(train, rows, p, info, times, md, buy):
    field = "flow" if buy else "label"
    ix = [i for i, r in enumerate(rows) if r[field] is not None]
    stats = {"all": len(rows), "valid": len(ix)}
    if not ix:
        return stats
    keep = [rows[i] for i in ix]
    archived = times is not None
    y = np.array([r[field][0 if buy else 3] for r in keep], float)
    issuer = demand_check.Compare(keep, archived, {r["g"] for r in train})
    reference = "pooled_buy" if buy else "pooled"
    direct = "pooled_buy" if buy else "direct"
    time = blocks([times[i] for i in ix]) if archived else None
    measure = {}
    for k, data in p.items():
        if k.endswith("_buy") != buy:
            continue
        a = data[ix]
        record = first_flow_check.scores(issuer, y, a, p[reference][ix])
        loss = (a - y) ** 2
        if not archived:
            for field in (
                "prior_creator_n",
                "prior_creator_delta",
                "unseen_creator_delta",
            ):
                del record["paired"][field]
        if not buy:
            record["vs_direct"] = issuer.compare(loss, (p[direct][ix] - y) ** 2)
        if archived:
            record["block_ci95"] = time.compare(loss, (p[reference][ix] - y) ** 2)[
                "ci95"
            ]
        cut = md["threshold"][k]
        record["cut"] = cut
        record["high"] = demand_check.group(keep, y, a, a >= cut)
        bins = np.digitize(a, [0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80])
        record["ece"] = float(np.abs(np.bincount(bins, weights=a - y)).sum() / len(y))
        measure[k] = record
    stats.update(hits=int(y.sum()), reference=reference, arms=measure)
    if not buy:
        errors = {}
        for name in ("pooled", "volume"):
            lo = info[name + "_floor"][ix]
            hi = info[name + "_ceil"][ix]
            bounds = np.stack(((y - lo) ** 2, (y - hi) ** 2))
            errors[name] = bounds.min(0), bounds.max(0)
            measure[name]["mean_interval_width"] = float((hi - lo).mean())
            measure[name]["max_interval_width"] = float((hi - lo).max())
        stats["numerical_envelope"] = [
            float((errors["volume"][0] - errors["pooled"][1]).mean()),
            float((errors["volume"][1] - errors["pooled"][0]).mean()),
        ]
        stats["max_alias_bound"] = max(
            float(q.max()) for k, q in info.items() if k.endswith("aliasing")
        )
    return stats


def evaluate(sample, refit):
    frozen = model()
    history = sample == "record"
    if refit:
        require(history, "Fit on archive only")
        flow_fit.close(json.loads(encode(v.freeze())), frozen)
    md = frozen["model"]
    times = None
    if history:
        rows, seqs, volumes = v.load(False)
        source = v.SAMPLE
        match = flow_fit.evidence()["data"]["80"]["test"]
        require(
            all(
                a["x"] == b["x"] and a["day"] == b["day"] and a["net"] == b["net"]
                for a, b in zip(match, rows, strict=True)
            ),
            "Unverified times",
        )
        times = [r["t0"] for r in match]
        path = d.REPORT
    else:
        suffix = "smoke" if sample == "smoke" else "post"
        parent = d.OUT / suffix / "records.json.gz"
        source = digest(parent)
        raw = json.loads(gzip.decompress(parent.read_bytes()))
        require(
            raw["fit"] == PIN
            and raw["sample"] == sample
            and raw["plan"] == v.PLAN
            and (
                sample == "smoke"
                or raw["slots"] == [read(d.PLAN, v.PLAN)["future"]["slot"]]
            ),
            "Different volume sample",
        )
        rows = raw["rows"]
        seqs = raw["seqs"]
        volumes = raw["volumes"]
        path = d.OUT / ("future.json" if sample == "future" else "smoke/report.json")
    pred, info = v.forecast(md, [r["x"] for r in rows], seqs, volumes, interval=True)
    if not history:
        flow_fit.close({k: x.tolist() for k, x in pred.items()}, raw["forecast"])
    train = d.reserve_fit.input_rows()[0]
    buy = summarize(train, rows, pred, info, times, md, True)
    result = summarize(train, rows, pred, info, times, md, False)
    if history:
        prior = read(d.PLAN, v.PLAN)["prior_study"]
        old = HOME.parents[2] / "research/ton_v3_plus_arrival_econ/summary.json"
        if not old.exists():
            old = HOME / "evidence/arrival_econ.json"
        q = read(old, prior)["historical"]["models"]
        for k, r in (("pooled", "marked_pooled"), ("direct", "reserve_independent")):
            flow_fit.close(
                result["arms"][k]["paired"]["model"], q[r]["reserve"]["brier"]
            )
        flow_fit.close(
            buy["arms"]["pooled_buy"]["paired"]["model"], 0.07495437555427036
        )
    return path, {
        "fit": PIN,
        "code": digest(__file__),
        "sample": sample,
        "source": source,
        "sufficient": result,
        "external": buy,
        "promotion": False,
        "execution_allowed": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=("record", "future", "smoke"))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        path, result = evaluate(args.sample, args.refit)
    if args.verify:
        flow_fit.close(result, read(path))
        print("verified", digest(path))
    else:
        print(check_write(path, encode(result, pretty=True)))
    for task in ("sufficient", "external"):
        a = result[task]
        print(
            task,
            a["valid"],
            a.get("hits"),
            a.get("numerical_envelope"),
            a.get("max_alias_bound"),
        )
        for k, r in a.get("arms", {}).items():
            b = r["paired"]
            h = r["high"]
            print(
                k,
                b["model"],
                b["reduction_pct"],
                b["ci95"],
                r["ap"],
                h["n"],
                h["simulated_positive"],
                h["simulated_mean_ton"],
            )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    main()
