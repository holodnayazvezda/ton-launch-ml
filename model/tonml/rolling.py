"""Local full refit of the first-minute price model. Only immutable JSON is used at inference."""

from __future__ import annotations

from pathlib import Path

from .core import END, HOME, OBSERVE, digest, iso, read, require, utc
from .mark_plan import ALERT, COST, HOLD, LAG, ORDERS, STAKE
from .mark_runtime import PLAN_SHA, TABLES, quote, source_digests
from .market import COMPACT, FACTORY, FULL

BASE = HOME / "rolling"
RELEASE = BASE / "release"
PLAN = "8f85982d1678bbef0a2fa0a7ac9da8055e109a25af8da57c3496a14f0e6abaae"
INITIAL = utc("2026-12-28")
DEPTH = 1024
PARTS = 4
HEADS = dict(win="win", activity="active", loss="loss_or_missing")
OUTPUTS = {"win": "p_positive_mark", "activity": "p_activity", "loss": "p_loss20_or_unavailable"}
ASSETS = (
    "model.json",
    "fit.json",
    "training.jsonl",
    "calibration.jsonl",
    "training_keys.jsonl",
    "sources.json",
    "support.json",
)
CODE = ("rolling.py", "rolling_data.py", "rolling_fit.py")


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["source"] == digest(TABLES / "index.json")
        and spec["recipe"] == PLAN_SHA
        and spec["clock"] == [OBSERVE, OBSERVE + LAG, OBSERVE + LAG + HOLD]
        and tuple(map(tuple, spec["folds"])) == ORDERS
        and spec["maturity"] == END
        and STAKE == spec["stake"]
        and COST == spec["overhead"],
        "Wrong full refit context",
    )
    return spec


def code():
    return dict(**source_digests(), **{"tonml/" + n: digest(Path(__file__).with_name(n)) for n in CODE})


def validate(m, cutoff):
    require(
        m["rolling_plan"] == PLAN
        and m["factory"] == FACTORY
        and m["algorithm"] == "curve_logit"
        and m["decision"] == OBSERVE
        and m["entry_lag"] == LAG
        and m["hold"] == HOLD
        and m["valid_from"] == iso(cutoff)[:10]
        and m["cutoff"] == cutoff
        and m["latest_available"] <= cutoff
        and m["position_nanoton"] == STAKE
        and m["extra_cost_nanoton"] == COST
        and m["alert"] == ALERT
        and m["calibration_n"] >= DEPTH
        and m["fit_n"] > m["calibration_n"]
        and tuple(m["value"]["columns"]) == FULL
        and m["value"]["kind"] == "capped_value",
        "Invalid full refit",
    )
    for key, target in HEADS.items():
        h = m[key]
        cal = h["calibration"]
        require(
            h["target"] == target
            and h["conditional"] is False
            and h["train_n"] == m["fit_n"]
            and cal["n"] == m["calibration_n"]
            and tuple(h["estimator"]["columns"]) == (COMPACT if key == "win" else FULL)
            and h["estimator"]["kind"] == ("logit" if key == "win" else "hist")
            and 0.1 <= cal["slope"] <= 3
            and -5 <= cal["intercept"] <= 5,
            "Inconsistent rolling predictor",
        )
    return m


def load(folder=None):
    design()
    out = Path(folder or RELEASE).resolve()
    doc = read(out / "fit.json")
    require(
        doc["plan"] == PLAN
        and doc["code"] == code()
        and set(doc["files"]) == set(ASSETS) - {"fit.json"}
        and doc["cutoff"] >= INITIAL,
        "Unknown rolling refit",
    )
    for name, pin in doc["files"].items():
        path = out / name
        require(path.resolve() == path and digest(path) == pin, "Modified rolling evidence " + name)
    sha = doc["files"]["model.json"]
    m = validate(read(out / "model.json", sha), doc["cutoff"])
    require(
        m["fit_n"] == doc["fit_n"] and m["calibration_n"] == doc["calibration_n"],
        "Changed evidence counts",
    )
    return m, sha


def forecast(payload, m, sha):
    from .barriers import market_key
    from .market import market_inputs

    x = market_inputs(payload)
    require(x["t0"] >= m["cutoff"], "Activation before complete refit information")
    answer = quote(payload, m, sha)
    k = market_key(x)
    n = m["curve_counts"].get(k, 0)
    return dict(
        **{**answer, "model": "rolling_curve_logit", "valid_from": iso(m["cutoff"])},
        curve_support=dict(key=k, fit=n, unseen_in_fit=n == 0),
        fit_n=m["fit_n"],
        calibration_n=m["calibration_n"],
        availability_at_decision_verified=False,
        execution_allowed=False,
    )
