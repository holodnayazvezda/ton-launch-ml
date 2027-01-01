"""Reproduce the waiting-time experiment, without reading any external source."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import arrivals_audit, arrivals_fit, phase_math, route_audit
from . import timing_design as d
from . import timing_math as tm
from .sources import HOME, check_write

PLAN = "44fba312c63a836681f38e751e91c456fbeed4c155233bdac6705015c767e4d7"


def compile_model(verify):
    design = read(d.PLAN, PLAN)
    stamp = read(d.FREEZE)["time_ns"] if d.FREEZE.exists() else time.time_ns()
    require(
        design["time_ns"] <= stamp < design["future"]["start"] * 10**9
        and design["code"] == digest(d.__file__)
        and design["process"] == arrivals_audit.PIN
        and design["series"] == arrivals_fit.COUNTS
        and design["survival"] == digest(phase_math.__file__)
        and design["arms"] == list(d.ARMS)
        and design["seed"] == d.SEED
        and design["deadlines_after_entry"] == list(d.MARKS),
        "Waiting time protocol changed",
    )
    params = arrivals_audit.weights()["params"]
    counts, records = arrivals_fit.load()
    early = counts["recent"]
    labels = [tm.outcome(s) for s in early]
    require(
        len(early) == 847
        and all(
            bool(r["flow"][0]) == (y <= tm.W)
            for y, r in zip(labels, records["recent"], strict=True)
        ),
        "Wrong training target",
    )
    compiled = {
        "time_ns": stamp,
        "plan": PLAN,
        "core": digest(tm.__file__),
        "replay": digest(__file__),
        "historical_times": np.bincount(labels, minlength=tm.W + 2)[1:].tolist(),
        "conditional": tm.empirical(labels).tolist(),
        "rules": tm.rules(params),
        "execution_allowed": False,
        "promotion": False,
    }
    # Reproduce all terminal masses on the training cohort before freezing.
    tm.forecast(
        params,
        compiled["rules"],
        np.asarray(compiled["conditional"]),
        [r["x"] for r in records["recent"]],
        [arrivals_audit.prefix_only(s) for s in early],
    )
    if verify:
        stored = read(d.FREEZE)
        for key, value in compiled.items():
            if key != "rules":
                require(stored[key] == value, "Forecast specification drift")
        for a, b in zip(stored["rules"], compiled["rules"], strict=True):
            require(
                abs(a[0] - b[0]) < 1e-12
                and np.allclose(a[1], b[1], rtol=0, atol=1e-12),
                "Waiting time operator mismatch",
            )
        compiled = stored
    else:
        check_write(d.FREEZE, encode(compiled))
    return params, compiled, counts["late"], records["late"]


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(obj, 12) if type(obj) is float else obj


def run(sample, verify=False):
    params, operator, seq, late = compile_model(verify or sample == "extra")
    original = sample == "record"
    _, plan = route_audit.frozen(False)
    x, seen, meta, _, blocks, src, total = (
        route_audit.history() if original else route_audit.later("extra", plan)
    )
    q = tm.forecast(
        params, operator["rules"], np.asarray(operator["conditional"]), x, seen
    )
    doc = {
        "sample": sample,
        "operator": digest(d.FREEZE),
        "input": src,
        "factory": total if not original else None,
        "execution_allowed": False,
        "promotion": False,
    }
    if original:
        labels = [tm.outcome(s) for s in seq]
        require(
            len(seq) == 606
            and all(
                a == arrivals_audit.prefix_only(s) and (y <= tm.W) == bool(r["flow"][0])
                for a, s, r, y in zip(seen, seq, late, labels, strict=True)
            ),
            "Mismatched timing target",
        )
    else:
        side = d.OUT / "extra_labels.json"
        log = read(side)
        require(
            log["parent"] == src
            and log["operator"] == doc["operator"]
            and not log["execution_allowed"]
            and log["ledger"] == digest(HOME / "extension_hour/after.json"),
            "Additional observation changed",
        )
        labels = log["waiting"]
        doc["labels"] = digest(side)
    doc["metrics"] = tm.evaluate(q, labels, meta, blocks)
    path = d.REPORT if original else d.OUT / "extra_report.json"
    if verify:
        require(read(path) == rounded(doc), "Timing replay changed")
    else:
        check_write(path, encode(rounded(doc), pretty=True))
    print(digest(path), doc["metrics"].get("timed_vs_same_total", {}))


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
