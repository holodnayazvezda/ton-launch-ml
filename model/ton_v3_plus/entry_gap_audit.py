"""Paired comparisons on immutable observations. Empty samples are valid."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import (
    arrivals_audit,
    arrivals_fit,
    arrivals_view,
    demand_check,
    distribution,
    entry_gap,
    partition,
    payoff_check,
    phase_math,
    route_audit,
)
from . import entry_gap_design as d
from .sources import check_write

PLAN = "a433a60f43b9293b2058ab0f4f54c227456580cbb17f42d2b407aee9a1a63b69"


def prepare(verify):
    spec = read(d.PLAN, PLAN)
    parent, plan = route_audit.frozen(False)
    now = read(d.FREEZE)["time_ns"] if d.FREEZE.exists() else time.time_ns()
    require(
        spec["code"] == digest(d.__file__)
        and spec["process"] == arrivals_view.FIT
        and spec["clusters"] == digest(phase_math.__file__)
        and spec["forest"] == digest(distribution.__file__)
        and spec["grid"] == digest(partition.__file__)
        and spec["series"] == arrivals_fit.COUNTS
        and spec["route"] == route_audit.PIN
        and spec["arms"] == list(d.ARMS)
        and spec["time_ns"] <= now < spec["future"]["start"] * 10**9,
        "Input or clock drift",
    )
    source, rows = arrivals_fit.load()
    forest, baseline, _ = payoff_check.load()
    rules = entry_gap.compile_rules(arrivals_audit.weights()["params"])
    archived = {
        "time_ns": now,
        "plan": PLAN,
        "geometry": digest(entry_gap.__file__),
        "audit": digest(__file__),
        "survivals": rules,
        "training": False,
        "promotion": False,
        "execution_allowed": False,
    }
    if verify:
        stored = read(d.FREEZE)
        for k, v in archived.items():
            if k != "survivals":
                require(v == stored[k], "Protocol changed")
        for a, b in zip(stored["survivals"], rules, strict=True):
            require(
                abs(a[0] - b[0]) < 1e-12
                and np.allclose(a[1], b[1], atol=1e-12, rtol=0),
                "Process mismatch",
            )
        rules = stored["survivals"]
    else:
        check_write(d.FREEZE, encode(archived, pretty=True))
    model = entry_gap.prepare(forest[0], baseline[0], source["recent"], rules)
    require(
        np.array_equal(
            model[3].reshape(847, 4, 6), np.array([q["grid"] for q in rows["recent"]])
        ),
        "Mismatched targets",
    )
    for s in source["recent"]:
        pre = [v for v in s if v[0] < 80]
        p = entry_gap.probabilities(rules, pre).reshape(2, 3).sum(0)
        require(
            abs(p[2] - arrivals_view.probability(parent["op"]["other"], pre)) < 1e-12
            and abs(1 - p[0] - arrivals_view.probability(parent["op"]["any"], pre))
            < 1e-12,
            "Incorrect integration over gap",
        )
    return model, plan, source["late"]


def interval(change, groups):
    _, ids = np.unique(groups, return_inverse=True)
    total = np.bincount(ids, weights=change)
    counts = np.bincount(ids)
    q = np.random.default_rng(d.SEED).integers(len(counts), size=(4000, len(counts)))
    return np.quantile(total[q].sum(1) / counts[q].sum(1), [0.025, 0.975]).tolist()


def metric(y, p):
    return {
        "brier": float(np.mean((y - p) ** 2)),
        "ap": demand_check.precision(y, p),
        "actual_count": int(y.sum()),
        "expected_count": float(p.sum()),
        "bias": float(np.mean(p - y)),
    }


def prediction(bundle, x, seen):
    raw = [entry_gap.predict(bundle, f, s) for f, s in zip(x, seen, strict=True)]
    return (
        np.asarray([r[0] for r in raw], float).reshape(-1, len(d.ARMS), 4, 6),
        np.asarray([r[1] for r in raw], float).reshape(-1, 2),
        np.asarray([r[2] for r in raw], int).reshape(-1, 3),
    )


def stats(bundle, forecasts, truth, meta, groups, blocks):
    q, b, f = forecasts
    n = len(meta)
    require(
        n == len(q) == len(b) == len(f) == len(truth) == len(groups),
        "Different cohorts",
    )
    table = {
        "n": n,
        "train_group_support": np.bincount(bundle[2], minlength=6).tolist(),
        "test_group_support": np.bincount(
            np.asarray(groups, dtype=int), minlength=6
        ).tolist(),
        "fallback": dict(zip(d.ARMS[2:], f.sum(axis=0).tolist(), strict=True)),
    }
    if not n:
        return table
    y = entry_gap.classes(truth)
    gap = (np.asarray(groups) >= 3).astype(float)
    require(
        np.isfinite(q).all() and (q >= -1e-10).all() and (q <= 1 + 1e-10).all(),
        "Invalid output",
    )
    table["gap"] = {
        name: metric(gap, b[:, j]) for j, name in enumerate(("forest", "process"))
    }
    table["mismatches"] = {
        "miss_no_gap": [int(u) for u in y[gap == 0, :, 4].sum(axis=0)],
        "miss_at_gap": [int(u) for u in y[gap == 1, :, 4].sum(axis=0)],
    }
    table["arms"] = {}
    risk = (q - y[:, None, :, :]) ** 2
    for i, arm in enumerate(d.ARMS):
        report = {
            "mean_brier": float(np.mean(risk[:, i])),
            "fields": dict(
                zip(
                    partition.FIELDS, risk[:, i].mean(axis=(0, 1)).tolist(), strict=True
                )
            ),
            "by_size": {},
        }
        for j, s in enumerate(partition.SIZES):
            report["by_size"][str(s)] = {
                field: metric(y[:, j, k], q[:, i, j, k])
                for k, field in enumerate(partition.FIELDS)
            }
        table["arms"][arm] = report
    delta = (risk[:, 2, :, 4] - risk[:, 0, :, 4]).mean(1)
    paired = {"difference": float(np.mean(delta))}
    if blocks is not None:
        issuers = np.array([v[1] for v in meta])
        days = np.array([v[0] for v in meta])
        paired.update(
            issuer=interval(delta, issuers),
            utc_six_hour=interval(delta, blocks),
            leave_one_day={
                str(day): float(delta[days != day].mean()) for day in sorted(set(days))
            },
            omit_best_ten=float(np.sort(delta)[10:].mean()),
        )
    table["paired_miss"] = paired
    return table


def rounded(d):
    if isinstance(d, dict):
        return {k: rounded(v) for k, v in d.items()}
    if isinstance(d, list):
        return [rounded(v) for v in d]
    return round(d, 12) if type(d) is float else d


def run(sample, verify=False):
    bundle, plan, late = prepare(verify or sample == "extra")
    original = sample == "record"
    x, seen, meta, truth, blocks, pin, total = (
        route_audit.history() if original else route_audit.later("extra", plan)
    )
    forecasts = prediction(bundle, x, seen)
    if original:
        require(
            all(
                a == [v for v in t if v[0] < 80]
                for a, t in zip(seen, late, strict=True)
            ),
            "Different prefix",
        )
        groups = [entry_gap.group(t) for t in late]
    else:
        later = read(d.OUT / "extra_labels.json")
        require(
            later["parent"] == pin
            and later["operator"] == digest(d.FREEZE)
            and not later["execution_allowed"],
            "Incorrect follow-up",
        )
        groups = later["groups"]
    out = {
        "sample": sample,
        "operator": digest(d.FREEZE),
        "input": pin,
        "total": total,
        "metrics": stats(bundle, forecasts, truth, meta, groups, blocks),
        "promotion": False,
        "training": False,
        "execution_allowed": False,
    }
    if not original:
        out["labels"] = digest(d.OUT / "extra_labels.json")
    path = d.REPORT if original else d.OUT / "extra_report.json"
    if verify:
        require(read(path) == rounded(out), "Entry-gap replay changed")
    else:
        check_write(path, encode(rounded(out), pretty=True))
    print(digest(path), out["metrics"].get("paired_miss", {}))


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Archive only")

    sys.addaudithook(offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=("record", "extra"))
    parser.add_argument("--verify", action="store_true")
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))
