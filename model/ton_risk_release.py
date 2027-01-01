"""Time-pin the isolated six-outcome challenger before its first validation window."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import ton_levels_release as lab
import ton_prefix_risk as model
from tonml.core import DATA, digest, encode, read, require

OUT = DATA / "ton_fleet/risk_panel/future"
PLAN = "6b1ad1c1032e6b2ffeab1146df8db954d100a1bd1136351e09451430d2de6e7e"
RATE = "e890f968ebb43b6850016d1a73fa9a096609d3d323a535d633826c303984ee38"
PARENT = "90edd4389709cb74971e9261c5329a17417287fb06fdce0f67ff1643798e70fd"
PARITY = "0b3476e8ba9f52fa18fbf58a482623d863946f7352442462deaf523af534b4c4"
TRIAL = "2e7821b5a670941da84d2f5022505eb0974d25ddc91f8b80b2e689defbb5634f"


def expected():
    spec = read(OUT / "plan.json", PLAN)
    additional = read(OUT / "rate/plan.json", RATE)
    parity = read(OUT / "parity.json", PARITY)
    report = read(OUT.parent / "shared/report.json", TRIAL)
    scope = read(DATA / "ton_fleet/prospective/plan.json", lab.FORECAST_PLAN)
    require(
        spec["study"] == TRIAL == parity["trial"] == additional["training"]
        and spec["experiment"] == report["plan"]
        and spec["up"] == PARENT
        and additional["parent"] == PLAN == parity["plan"]
        and spec["prospective"] == lab.FORECAST_PLAN
        and len(scope["windows"]) == 4
        and parity["runtime"] == digest(model.__file__)
        and parity["core"] == report["math"] == digest(model.smooth.__file__)
        and parity["profiles"] == 30937
        and parity["max_abs"] < 1e-12
        and parity["launches"] == report["summary"]["launches"] == 7735
        and report["summary"]["max_availability"] < lab.parent.UNTIL
        and report["passes_screen"] is True
        and len(report["checks"]) == 6
        and all(ok is True for ok in report["checks"].values())
        and spec["execution_allowed"]
        is report["execution_allowed"]
        is additional["execution_allowed"]
        is False,
        "Unverified pilot protocol",
    )
    deps = (
        Path(__file__),
        Path(model.__file__),
        Path(model.smooth.__file__),
        Path(lab.__file__),
        Path(lab.model.__file__),
    )
    return {
        "schema": model.MODE,
        "plan": PLAN,
        "rate": RATE,
        "parent": PARENT,
        "trial": TRIAL,
        "parity": PARITY,
        "counts": report["summary"]["final"],
        "until": lab.parent.UNTIL,
        "clock_seconds": [15, 20, 80],
        "events": list(model.EVENTS),
        "future": scope["windows"],
        "runtime": {f.name: digest(f) for f in deps},
        "shadow_only": True,
        "prospective": lab.FORECAST_PLAN,
        **model.SAFE,
    }


def load(pin):
    require(type(pin) is str and len(pin) == 64, "Missing risk release digest")
    doc = read(OUT / "release.json", pin)
    previous = lab.load(PARENT)
    stamp = doc["issued_ns"]
    require(
        type(stamp) is int
        and previous["issued_ns"] <= stamp < lab.START * lab.NS
        and stamp <= time.time_ns()
        and doc == {**expected(), "issued_ns": stamp}
        and doc["future"] == previous["future"]
        and doc["until"] == previous["until"],
        "Invalid pilot release",
    )
    return {**doc, "id": pin, "base": previous}


def issue():
    from tonml.lab_early_probe import publish_once

    evidence = expected()
    report = read(OUT.parent / "shared/report.json", TRIAL)
    proof = read(OUT / "parity.json", PARITY)
    require(
        proof["code"] == digest(Path(__file__).with_name("ton_risk_parity.py"))
        and report["code"] == digest(Path(__file__).with_name("ton_r2_risk_shared.py"))
        and all(
            digest(OUT.parent / "shared" / f) == h for f, h in report["files"].items()
        ),
        "Training proof changed",
    )
    previous = lab.load(PARENT)
    path = OUT / "release.json"
    stamp = time.time_ns()
    require(
        not path.exists() and previous["issued_ns"] <= stamp < lab.START * lab.NS,
        "Risk window has opened or the artifact exists",
    )
    publish_once(path, encode({**evidence, "issued_ns": stamp}))
    return load(digest(path))


def forecast(pair, rows, t0, release):
    """Build the primary response, plus a predeclared frequency comparison."""
    record = model.forecast(pair, rows, t0, release)
    d = record["profiles"]
    stakes = [s for s in model.prefix.STAKES if d[s]["status"] == "ok"]
    if stakes:
        extra = model.smooth.forecast([d[s]["raw"] for s in stakes], *release["counts"])
        for s, q in zip(stakes, extra["historical"], strict=True):
            require(q[-1] == d[s]["conditional"][-1], "Altered +20")
            d[s]["frequency"] = q
    for v in d.values():
        v.setdefault("frequency", None)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    m = cli.add_mutually_exclusive_group(required=True)
    m.add_argument("--issue", action="store_true")
    m.add_argument("--verify")
    opt = cli.parse_args()
    state = issue() if opt.issue else load(opt.verify)
    print("Release", state["id"], state["issued_ns"], state["counts"])
