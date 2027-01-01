"""Paired Brier for multiple external buys, before looking at volatility or payout."""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import arrivals_audit, demand_check, flow_fit
from . import arrivals_fit as base
from . import count_design as d
from . import count_model as c
from .sources import check_write

PIN = "8cbce2a3c9ef5d3aca630ea3c29fe7af7895d105b5d255c1b45d6c792ceb430b"


def model():
    z = read(d.MODEL, PIN)
    spec = read(d.PLAN, c.PLAN)
    require(
        z["code"] == digest(c.__file__)
        and z["process"] == arrivals_audit.PIN
        and z["plan"] == c.PLAN
        and z["sample"] == base.COUNTS
        and tuple(z["targets"]) == d.AT
        and z["time_ns"] < spec["future"]["start"] * 10**9
        and not z["promotion"],
        "Wrong count forecast",
    )
    return z


def paired(rows, amount, p, trained, historical, known):
    require(len(rows) == len(amount) == len(p["base"]), "Count lengths")
    keep = np.array([r["flow"] is not None for r in rows], bool)
    stats = {"total": len(rows), "valid": int(keep.sum())}
    if not keep.any():
        return stats
    board = [r for r, k in zip(rows, keep, strict=True) if k]
    targets = (amount[keep, None] >= np.array(d.AT)[None, :]).astype(float)
    require(
        np.array_equal(targets[:, 0], [r["flow"][0] for r in board]),
        "Buy count mismatch",
    )
    ref = (p["base"][keep] - targets) ** 2
    table = demand_check.Compare(board, historical, known)
    out = {}
    for arm, values in p.items():
        prob = values[keep]
        loss = (prob - targets) ** 2
        a, b = loss[:, 1:].mean(1), ref[:, 1:].mean(1)
        comparison = table.compare(a, b)
        benefit = np.bincount(table.index, weights=a - b)
        comparison["drop_10_delta"] = demand_check.avg(
            (a - b)[~np.isin(table.index, np.argsort(benefit, kind="stable")[:10])]
        )
        comparison["equal_issuer_delta"] = float((benefit / table.counts).mean())
        results = {}
        for i, k in enumerate(d.AT):
            q = prob[:, i]
            y = targets[:, i]
            upper = trained["q90"][arm][i]
            clipped = np.clip(q, 1e-15, 1 - 1e-15)
            results[str(k)] = {
                "predicted": float(q.mean()),
                "actual": float(y.mean()),
                "hits": int(y.sum()),
                "logloss": float(
                    -np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
                ),
                "ap": demand_check.precision(y, np.round(q, 12)),
                "brier": table.compare(loss[:, i], ref[:, i]),
                "q90": upper,
                "high": demand_check.group(board, y, q, q >= upper),
                "rest": demand_check.group(board, y, q, q < upper),
            }
        out[arm] = {"average": comparison, "levels": results}
    stats["arms"] = out
    return stats


def evaluate(sample, refit):
    params = model()
    if refit:
        require(sample == "record", "Historical refit only")
        flow_fit.close(c.freeze(), params)
    tapes, splits = base.load()
    if sample == "record":
        inputs = base.COUNTS
        rows = splits["late"]
        seqs = tapes["late"]
        prefixes = [arrivals_audit.prefix_only(s) for s in seqs]
        amount = c.hits(seqs)
        output = d.REPORT
    else:
        suffix = "smoke" if sample == "smoke" else "post"
        parent = d.m.OUT / suffix / "rows.json.gz"
        prefix = base.d.OUT / suffix / "prefixes.json.gz"
        q = json.loads(gzip.decompress(prefix.read_bytes()))
        path = d.OUT / suffix / "hits.json"
        counts = read(path)
        doc = json.loads(gzip.decompress(parent.read_bytes()))
        require(
            counts["prefix"] == digest(prefix)
            and counts["fit"] == PIN
            and q["demand"] == digest(parent)
            and counts["sample"] == doc["sample"] == q["sample"] == sample
            and q["slots"] == doc["slots"]
            and (
                sample == "smoke"
                or q["slots"] == read(d.PLAN, c.PLAN)["future"]["slots"]
            ),
            "Mismatched calendar",
        )
        rows = doc["rows"]
        inputs = digest(path)
        amount = np.array(counts["hits"], int)
        prefixes = q["prefixes"]
        output = d.OUT / ("future.json" if sample == "future" else "smoke/report.json")
    p = c.predict(params["direct"], [r["x"] for r in rows], prefixes)
    known = {r["g"] for r in splits["recent"]}
    result = paired(rows, amount, p, params, sample == "record", known)
    return output, {
        "fit": PIN,
        "code": digest(__file__),
        "sample": sample,
        "inputs": inputs,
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
        output, result = evaluate(args.sample, args.refit)
    if args.verify:
        flow_fit.close(result, read(output))
        print("verified", digest(output))
    else:
        print(check_write(output, encode(result, pretty=True)))
    for k, item in result["metrics"].get("arms", {}).items():
        v = item["average"]
        print(
            k,
            v["model"],
            v["reduction_pct"],
            v["ci95"],
            [round(x["brier"]["model"], 6) for x in item["levels"].values()],
        )


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    main()
