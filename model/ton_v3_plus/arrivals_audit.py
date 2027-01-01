"""Paired error of buying activity forecasts, separately from any economic outcome."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import arrivals_design as d
from . import arrivals_fit as fit
from . import arrivals_math as ma
from . import demand_check, demand_view, flow_fit
from .sources import check_write

PIN = "cc9e84677003397c47d874a5fb818c5525b85a71cc0b2a198c39a0d9a8bb8c7c"


def weights():
    frozen = read(d.MODEL, PIN)
    conf = read(d.DESIGN, fit.PLAN)
    require(
        frozen["engine"] == digest(ma.__file__)
        and frozen["code"] == digest(fit.__file__)
        and frozen["inputs"] == fit.COUNTS
        and frozen["plan"] == fit.PLAN
        and conf["time_ns"] <= frozen["time_ns"] < conf["future"]["start"] * 10**9
        and not frozen["promotion"]
        and not frozen["execution_allowed"],
        "Model mismatch",
    )
    return frozen


def prefix_only(seq):
    return [v for v in seq if v[0] < d.START]


def assess(train, rows, p, params, *, archived):
    keep = np.asarray([r["flow"] is not None for r in rows], bool)
    stats = {"total": len(rows), "n": int(keep.sum()), "dropped": int((~keep).sum())}
    if not keep.any():
        return stats
    board = [r for r, k in zip(rows, keep, strict=True) if k]
    y = np.array([r["flow"][0] for r in board], float)
    pred = p[keep]
    stats.update(hits=int(y.sum()), issuers=len(set(r["g"] for r in board)))
    cmp = demand_check.Compare(board, archived, {r["g"] for r in train})
    reference = pred[:, fit.LABELS.index("ridge")]
    losses = (y - reference) ** 2
    table = {}
    for i, name in enumerate(fit.LABELS):
        a = pred[:, i]
        clipped = np.clip(a, 1e-15, 1 - 1e-15)
        err = (y - a) ** 2
        q = params["q90"][name]
        pair = cmp.compare(err, losses)
        delta = err - losses
        order = np.argsort(np.bincount(cmp.index, weights=delta), kind="stable")
        keep10 = ~np.isin(cmp.index, order[:10])
        pair["drop_10_delta"] = demand_check.avg(delta[keep10])
        groups = np.digitize(a, [0.05, 0.10, 0.20, 0.40, 0.60, 0.80])
        table[name] = {
            "brier": float(err.mean()),
            "log_loss": float(
                -np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
            ),
            "ap": demand_check.precision(y, np.round(a, 12)),
            "estimated": float(a.mean()),
            "actual": float(y.mean()),
            "ece": float(np.abs(np.bincount(groups, weights=a - y)).sum() / len(y)),
            "high": demand_check.group(board, y, a, a >= q),
            "rest": demand_check.group(board, y, a, a < q),
            "q90": q,
            "vs_ridge": pair,
        }
    stats["models"] = table
    return stats


def evaluate(sample, refit):
    frozen = weights()
    if refit:
        require(sample == "record", "Refit uses only the historical rows")
        flow_fit.close(frozen, fit.freeze())
    data, splits = fit.load()
    params = frozen["params"]
    if sample == "record":
        inputs = fit.COUNTS
        rows = splits["late"]
        seqs = data["late"]
        require(
            len(rows) == len(seqs) == 606
            and all("2026-12-28" <= r["day"] < "2027-01-01" for r in rows),
            "Late sample changed",
        )
        prefixes = [prefix_only(seq) for seq in seqs]
        x = [r["x"] for r in rows]
        output = d.REPORT
    else:
        suffix = "smoke" if sample == "smoke" else "post"
        parent = d.m.OUT / suffix / "rows.json.gz"
        parent_data = json.loads(gzip.decompress(parent.read_bytes()))
        records = d.OUT / suffix / "prefixes.json.gz"
        inputs = digest(records)
        q = json.loads(gzip.decompress(records.read_bytes()))
        require(
            q["fit"] == PIN
            and q["demand"] == digest(parent)
            and parent_data["fit"] == demand_view.FIT
            and parent_data["sample"] == sample == q["sample"]
            and parent_data["slots"] == q["slots"]
            and (sample == "smoke" or q["slots"] == d.m.study()["future"]["slots"]),
            "Mismatched timing",
        )
        rows = parent_data["rows"]
        x = [r["x"] for r in rows]
        prefixes = q["prefixes"]
        output = d.OUT / ("future.json" if sample == "future" else "smoke/report.json")
    prediction = fit.forecast(params, x, ma.series(prefixes, 80))
    pred_hash = sha256(encode(prediction.tolist())).hexdigest()
    if sample == "record":
        require(
            all(
                bool(r["flow"][0]) == any(t >= 85 and role == 0 for t, role in seq)
                for r, seq in zip(rows, seqs, strict=True)
            ),
            "Late target changed",
        )
    else:
        require(q["forecast"] == pred_hash, "Observed forecast drift")
    result = assess(
        splits["recent"], rows, prediction, params, archived=sample == "record"
    )
    if sample == "record":
        require(
            result["hits"] == 64
            and abs(result["models"]["ridge"]["brier"] - 0.08266025187908246) < 1e-10,
            "Mismatched existing demand arm",
        )
    return output, {
        "fit": PIN,
        "code": digest(__file__),
        "sample": sample,
        "metrics": result,
        "forecast": pred_hash,
        "inputs": inputs,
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
        output, doc = evaluate(args.sample, args.refit)
    if args.verify:
        flow_fit.close(doc, read(output))
        print("verified", digest(output))
    else:
        print(check_write(output, encode(doc, pretty=True)))
    for key, v in doc["metrics"].get("models", {}).items():
        print(key, round(v["brier"], 7), v["ap"], v["vs_ridge"]["reduction_pct"])


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("No API")

    sys.addaudithook(offline)
    main()
