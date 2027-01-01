"""An isolated, time-pinned, never-trading first-limit candidate, independent of wallet history."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import ton_prefix_levels as model
import ton_request_release as parent
from tonml.core import DATA, digest, encode, read, require

OUT = DATA / "ton_fleet/intent/levels"
PLAN = "d3b69e4213b3a6ca47baac2d6d958d2a24a46d5569311b86aa4c7d9035e159c4"
FIT = "adc19e8a697d0b18c75bd7861676a634812270c70a87ba83a694be3410f90589"
FORECAST_PLAN = "09a0d61730dfeafdb4a2710063b4a7798938aff6b67cfe93b0751ffd083576c3"
PARENT = "24ad5988cbe2068f55ed7468f04cb5919059804548d222a60dd0e443601e2558"
START = 1798639200
NS = 10**9


def expected():
    spec = read(OUT / "plan.json", PLAN)
    results = read(OUT / "report.json", FIT)
    scope = read(DATA / "ton_fleet/prospective/plan.json", FORECAST_PLAN)
    import datetime as dt

    lo = dt.datetime.strptime(
        scope["windows"][0].split("_")[0], "%Y%m%dT%H%M%SZ"
    ).replace(tzinfo=dt.UTC)
    require(
        spec["future"] == results["future"] == scope["windows"]
        and spec["parent"] == results["parent"] == scope["request"] == PARENT
        and spec["prospective"] == results["prospective"] == FORECAST_PLAN
        and int(lo.timestamp()) == START
        and len(scope["windows"]) == 4,
        "Period identity",
    )
    require(
        results["plan"] == PLAN
        and results["schema"] == "ton-levels-diagnostics-1"
        and results["runtime"] == digest(model.__file__)
        and results["eligible_for_observation"] is True
        and results["promotion"] is results["execution_allowed"] is False
        and all(value is True for value in results["checks"].values())
        and len(results["checks"]) == 9
        and results["max_error"] < 1e-12
        and results["count"] == 9888
        and results["latest"] < results["until"] == parent.UNTIL,
        "Release checks failed",
    )
    model.shift(0.2, 2, 1, results["weights"])
    files = (
        Path(__file__),
        Path(model.__file__),
        Path(parent.__file__),
        Path(parent.model.__file__),
    )
    return {
        "schema": model.MODE,
        "fit": FIT,
        "plan": PLAN,
        "parent": PARENT,
        "prospective": FORECAST_PLAN,
        "future": spec["future"],
        "weights": results["weights"],
        "clock_seconds": [15, 20, 80],
        "until": parent.UNTIL,
        "reason": "Primary unchanged. Improvements reverse after removing large issuers.",
        "runtime": {f.name: digest(f) for f in files},
        **model.SAFE,
    }


def load(pin):
    require(type(pin) is str and len(pin) == 64, "Missing release pin")
    doc = read(OUT / "release.json", pin)
    stamp = doc["issued_ns"]
    base = parent.load(PARENT)
    require(
        type(stamp) is int
        and base["issued_ns"] <= stamp < START * NS
        and stamp <= time.time_ns()
        and doc == {**expected(), "issued_ns": stamp},
        "Invalid version or publication time",
    )
    return {**doc, "base": base, "id": pin}


def issue():
    from tonml.lab_early_probe import publish_once

    evidence = expected()
    report = read(OUT / "report.json", FIT)
    data = read(OUT / "source.json", report["source"])
    require(
        data["plan"] == PLAN
        and data["inputs"] == digest(OUT / "inputs.json")
        and data["source"]
        == digest(Path(__file__).with_name("ton_r2_levels_source.py"))
        and data["engine"] == report["runtime"]
        and report["code"] == digest(Path(__file__).with_name("ton_r2_levels.py")),
        "Source or fitted parameters changed",
    )
    old = parent.load(PARENT)
    path = OUT / "release.json"
    stamp = time.time_ns()
    require(
        not path.exists() and old["issued_ns"] <= stamp < START * NS,
        "First test already open or release exists",
    )
    publish_once(path, encode({**evidence, "issued_ns": stamp}))
    return load(digest(path))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--issue", action="store_true")
    mode.add_argument("--verify")
    opt = cli.parse_args()
    version = issue() if opt.issue else load(opt.verify)
    print("Release", version["id"], version["issued_ns"], version["reason"])
