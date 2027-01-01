"""Paired, deterministic audit of the supplemental reserve transfer. No fitting."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import (
    demand_check,
    distribution,
    grid,
    partition,
    payoff_check,
    route_audit,
    route_core,
    size_math,
)
from . import size_design as design
from .sources import HOME, check_write

PLAN = "513e0a2cf2fc21303a0f699474d54d5810c0eeec8dc7853c3439572824c29f55"
REFERENCE = "8de7adea306266f6bdf14d732c912a0a234f0496cc3650552ddbc35267fc7a0a"
HISTORY = "f509d66d6a58870a76bfd24585c3f5113c330a4a766ea5bf0121a036e9e1a3c4"
OUTCOMES = "7a7b96dfbb0304b3fc3f3661f4c09c6426921698557c8feec76dbba154b1bd09"


def lock(verify):
    spec = read(design.PLAN, PLAN)
    stamp = read(design.FREEZE)["time_ns"] if design.FREEZE.exists() else time.time_ns()
    model, rule = route_audit.frozen(False)
    require(
        spec["code"] == digest(design.__file__)
        and spec["parent"] == route_audit.PIN
        and spec["formula"] == digest(route_core.__file__)
        and spec["forest"] == digest(distribution.__file__)
        and spec["hurdles"] == digest(grid.__file__)
        and model["time_ns"]
        < spec["time_ns"]
        <= stamp
        < spec["calendar"]["start"] * 10**9
        and spec["train_source"] == design.TRAIN
        and spec["test_source"] == design.TEST
        and digest(design.RECORD) == HISTORY
        and digest(design.OUT / "outcomes.json.gz") == OUTCOMES,
        "Transferred inputs changed",
    )
    raw = read(design.OUT / "reference.json", REFERENCE)
    ratios = raw["ratios"]
    require(
        raw["plan"] == PLAN
        and len(ratios) == 847
        and all(type(y) is type(x) is int and y > 0 for x, y in ratios)
        and not (raw["training"] or raw["execution_allowed"]),
        "Unknown reference data",
    )
    cls = model["op"]["classes"]
    require(
        sorted(cls[2] + cls[4]) == [i for i, (x, y) in enumerate(ratios) if x >= y],
        "Different 1 TON targets",
    )
    item = {
        "plan": PLAN,
        "time_ns": stamp,
        "reference": REFERENCE,
        "history": HISTORY,
        "test": OUTCOMES,
        "scoring": digest(__file__),
        "engine": digest(size_math.__file__),
        "parent": route_audit.PIN,
        "promotion": False,
        "training": False,
        "execution_allowed": False,
    }
    if verify:
        require(read(design.FREEZE) == item, "Changed operator")
        pin = digest(design.FREEZE)
    else:
        pin = check_write(design.FREEZE, encode(item, pretty=True))
    return model["op"], ratios, rule, pin


def interval(change, groups):
    _, ids = np.unique(groups, return_inverse=True)
    total = np.bincount(ids, weights=change)
    count = np.bincount(ids)
    rng = np.random.default_rng(design.SEED)
    q = rng.integers(len(count), size=(4000, len(count)))
    draws = total[q].sum(1) / count[q].sum(1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def losses(truth, forecast):
    require(
        len(truth) == len(forecast)
        and len(truth) > 0
        and np.isfinite(forecast).all()
        and (forecast >= 0).all()
        and (forecast <= 1).all(),
        "Empty or invalid forecast",
    )
    return {
        "brier": float(np.mean((truth - forecast) ** 2)),
        "ap": demand_check.precision(truth, forecast),
        "bias": float((forecast - truth).mean()),
        "expected": float(forecast.sum()),
    }


def pooled(delta, meta, blocks):
    current = {
        "n": len(delta),
        "difference": float(np.mean(delta)),
        "improved": int(np.sum(delta < -1e-12)),
        "worse": int(np.sum(delta > 1e-12)),
    }
    if blocks is not None:
        issuers = np.array([q[1] for q in meta])
        _, ids = np.unique(issuers, return_inverse=True)
        current.update(
            issuer_interval=interval(delta, issuers),
            six_hour_interval=interval(delta, blocks),
            issuer_weighted=float(
                (np.bincount(ids, weights=delta) / np.bincount(ids)).mean()
            ),
            remove_best_ten=float(np.sort(delta)[10:].mean()),
        )
    return current


def score(op, ratios, states, x, seq):
    forest, baseline, _ = payoff_check.load()
    result = []
    for state, features, tape in zip(states, x, seq, strict=True):
        view = grid.hurdle.Snapshot(**state)
        h = size_math.levels(view)
        weights = distribution.weights(forest[0], features)
        panel = size_math.solve(op, ratios, h, weights, tape)
        control = partition.view(baseline[0], features)
        for k, r in panel.items():
            r["grid"] = control[k]["positive"]
            r["disjoint_tail"] = control[k]["loss20"] + control[k]["miss"]
            r["nominal"] = control[k]["nominal20"]
        result.append(panel)
    return result


def compare(predictions, net, meta, blocks, deltas):
    n = len(net)
    require(len(predictions) == len(deltas) == len(meta) == n, "Length mismatch")
    out = {"n": n, "by_nanoton": {}}
    if not n:
        return out
    labels = []
    for arm in ("grid", "parent_positive", "p_positive"):
        pts = np.array([[r[str(s)][arm] for s in partition.SIZES] for r in predictions])
        labels.append(pts)
    grid0, parent, p = labels
    true = np.array([[float(y[0] > 0) for y in row] for row in net])
    flags = np.array([[y[1] for y in row] for row in net], int)
    require(
        np.array_equal(flags & 1, true) and np.array_equal(parent[:, 2], p[:, 2]),
        "Anchor or labels changed",
    )
    scores = (p - true) ** 2
    old = (parent - true) ** 2
    out["primary"] = pooled((scores - old).mean(1), meta, blocks)
    out["primary"].update(
        before=float(old.mean()),
        after=float(scores.mean()),
        grid=float(((grid0 - true) ** 2).mean()),
    )
    out["pairs_1_2"] = {
        "different_probability": int((np.abs(p[:, 2] - p[:, 3]) > 1e-12).sum()),
        "two_higher": int((p[:, 3] > p[:, 2] + 1e-12).sum()),
        "one_higher": int((p[:, 2] > p[:, 3] + 1e-12).sum()),
        "different_result": int((true[:, 2] != true[:, 3]).sum()),
        "mean_absolute_gap": float(np.abs(p[:, 2] - p[:, 3]).mean()),
    }
    for j, s in enumerate(partition.SIZES):
        k = str(s)
        a = [r[k] for r in predictions]
        row = {
            "supported": sum(q["supported"] for q in a),
            "positive": int(true[:, j].sum()),
            "miss": int(((flags[:, j] & 16) != 0).sum()),
            "unknown": int(((flags[:, j] & 8) != 0).sum()),
            "grid": losses(true[:, j], grid0[:, j]),
            "route": losses(true[:, j], parent[:, j]),
            "transfer": losses(true[:, j], p[:, j]),
            "joint_conflicts": {
                arm: sum(
                    q[arm] + q["disjoint_tail"] > 1 + 1e-12
                    or q[arm] + 1e-12 < q["nominal"]
                    for q in a
                )
                for arm in ("parent_positive", "p_positive")
            },
        }
        usable = [
            i for i, q in enumerate(a) if q["supported"] and deltas[i] is not None
        ]
        if len(usable) == n:
            y = np.array(
                [
                    float(d >= q["required_credit_nt"])
                    for q, d in zip(a, deltas, strict=True)
                ]
            )
            row["reserve"] = {
                "observed": int(y.sum()),
                "parent": losses(y, np.array([q["parent_flow"] for q in a])),
                "transfer": losses(y, np.array([q["p_flow"] for q in a])),
            }
        else:
            row["reserve"] = {"available": len(usable)}
        out["by_nanoton"][k] = row
    return out


def normalize(d):
    if isinstance(d, dict):
        return {k: normalize(v) for k, v in d.items()}
    if isinstance(d, list):
        return [normalize(v) for v in d]
    return round(d, 12) if type(d) is float else d


def evaluate(group, op, ratios, rule):
    history = group == "record"
    src = design.RECORD if history else design.OUT / "extra.json.gz"
    path = design.OUT / ("outcomes.json.gz" if history else "extra_outcomes.json.gz")
    features = json.loads(gzip.decompress(src.read_bytes()))
    x, tape, meta, net, blocks, pin, total = (
        route_audit.history() if history else route_audit.later("extra", rule)
    )
    require(
        features["plan"] == PLAN
        and features["meta"] == pin
        and not features["execution_allowed"],
        "Incorrect prefixes",
    )
    result = score(op, ratios, features["states"], x, tape)
    label = json.loads(gzip.decompress(path.read_bytes()))
    require(
        label["plan"] == PLAN
        and not label["execution_allowed"]
        and label["test"]
        == (design.TEST if history else digest(HOME / "extension_hour/after.json")),
        "Unpaired cash labels",
    )
    report = compare(result, net, meta, blocks, label["delta"])
    return {
        "sample": group,
        "inputs": digest(src),
        "outcomes": digest(path),
        "parent_input": pin,
        "total": total,
        "metrics": report,
    }


def run(group, verify=False):
    op, ratios, rule, pin = lock(verify or group != "record")
    record = normalize(evaluate(group, op, ratios, rule))
    record.update(
        operator=pin, execution_allowed=False, promotion=False, training=False
    )
    path = design.REPORT if group == "record" else design.OUT / "extra_report.json"
    if verify:
        require(read(path) == record, "Changed sensitivity study")
    else:
        check_write(path, encode(record, pretty=True))
    print(digest(path), record["metrics"].get("primary", {}))


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("record", "extra"))
    parser.add_argument("--verify", action="store_true")
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))
