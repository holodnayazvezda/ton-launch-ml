"""Locally pinned, research-only release of the two-feature Prefix adjustment."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import ton_prefix
import ton_prefix_request as model
from tonml.core import DATA, digest, encode, read, require

OUT = DATA / "ton_fleet/launch_origin/pair"
FIT = "81ecd1816a044642a02dbf7e6663cb96534ab9025c09fbc335bfade701a75f26"
PLAN = "bb7b5d5016c68efe42f8d8d247a32de297d944ed0252e64b4204c6480d2fac93"
UNTIL = 1798416000
TARGET = 1798610400


def evidence():
    from tonml import lab_first15_probe as observer

    spec = read(OUT / "plan.json", PLAN)
    results = read(OUT / "report.json", FIT)
    require(
        results["plan"] == PLAN
        and results["schema"] == "ton-prefix-request-experiment-1"
        and results["prefix"] == spec["prefix"]
        and results["eligible_for_pilot"] is True
        and results["promotion"] is results["execution_allowed"] is False
        and results["max_error"] < 1e-12
        and results["count"] == 9888
        and results["latest"] < results["until"] == UNTIL
        and all(results["checks"].values())
        and results["engine"] == digest(model.__file__),
        "Unreleased training evidence",
    )
    paths = (
        Path(__file__),
        Path(model.__file__),
        Path(observer.__file__),
        Path(observer.probe.feed.__file__),
        Path(observer.probe.feed.idx.__file__),
    )
    model.shift(0.2, True, 1.0, results["weights"])
    return {
        "schema": model.MODE,
        "fit": FIT,
        "plan": PLAN,
        "prefix": spec["prefix"],
        "until": UNTIL,
        "weights": results["weights"],
        "clock_seconds": [15, 20, 80],
        "test_windows": spec["future"],
        "runtime": {f.name: digest(f) for f in paths},
        **model.SAFE,
    }


def issue():
    from tonml.lab_early_probe import publish_once

    expected = evidence()
    src = read(OUT / "report.json", FIT)
    require(
        src["code"] == digest(Path(__file__).with_name("ton_r2_request_fit.py"))
        and all(digest(OUT / k) == v for k, v in src["files"].items()),
        "Changed parent experiment",
    )
    path = OUT / "release.json"
    previous = ton_prefix.load(expected["prefix"])
    stamp = time.time_ns()
    require(
        previous["issued_ns"] <= stamp < TARGET * 10**9 and not path.exists(),
        "Window has started or release already exists",
    )
    publish_once(path, encode({**expected, "issued_ns": stamp}))
    ready = digest(path)
    mdl = load(ready)
    print("Release", ready, mdl["issued_ns"])


def load(pin):
    path = OUT / "release.json"
    actual = read(path, pin)
    stamp = actual["issued_ns"]
    require(
        type(stamp) is int
        and stamp < TARGET * 10**9
        and stamp <= time.time_ns()
        and actual == {**evidence(), "issued_ns": stamp},
        "Future or changed release",
    )
    base = ton_prefix.load(actual["prefix"])
    require(base["issued_ns"] <= stamp, "Prefix timing mismatch")
    return {**actual, "id": pin, "base": base}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = cli.add_mutually_exclusive_group(required=True)
    actions.add_argument("--issue", action="store_true")
    actions.add_argument("--verify")
    opt = cli.parse_args()
    if opt.issue:
        issue()
    else:
        ready = load(opt.verify)
        print("Verified", ready["id"], ready["test_windows"])
