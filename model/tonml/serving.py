"""Small untrusted-input boundary around the immutable model implementations."""

from __future__ import annotations

import csv
import re
import time
from collections import Counter
from functools import lru_cache

from .barriers import market_key
from .core import END, HOME, TON, digest, iso, read, require, save, utc
from .drift import AVAILABLE, adjusted, load_snapshot
from .mark_runtime import SPLITS, TABLES, load_model
from .market import FACTORY

MAX_RECORD = 4 * 1024 * 1024
COVERAGE = HOME / "coverage.json"


def account_id(value):
    require(
        type(value) is str and bool(re.fullmatch(r"0:[0-9a-fA-F]{64}", value)),
        "Expected a raw workchain-0 address",
    )
    account = value.upper()
    require(account != FACTORY and account.startswith(FACTORY[:4]), "Expected a Uranus v3.1 Meme master")
    return account


def boundary(payload, now=None):
    require(type(payload) is dict and type(payload.get("launch")) is dict, "Missing launch object")
    account_id(payload["launch"].get("account"))
    until = payload.get("through_utc_exclusive")
    require(
        type(until) is int and until <= (time.time() if now is None else now),
        "Observation minute is still open",
    )


def records(stream, jsonl):
    if not jsonl:
        raw = stream.read(MAX_RECORD + 1)
        require(0 < len(raw) <= MAX_RECORD, "Empty or oversized input")
        yield raw
        return
    while True:
        line = stream.readline(MAX_RECORD + 1)
        if not line:
            return
        require(len(line) <= MAX_RECORD, "Oversized JSONL row")
        yield line


def catalogue():
    idx = read(TABLES / "index.json")
    bundles = [load_model(latest=flag)[0] for flag in (False, True)]
    result = {b["valid_from"]: dict(fit=Counter(), calibration=Counter()) for b in bundles}
    for split in ("development", *SPLITS):
        path = TABLES / (split + "_features.csv")
        require(idx["files"][path.name] == digest(path), "Changed model population")
        with path.open(newline="") as stream:
            for x in csv.DictReader(stream):
                t = int(x["t0"])
                key = market_key({k: float(x[k]) for k in ("base_fee_bps", "reserve_ton", "raised_ton")})
                for b in bundles:
                    item = result[b["valid_from"]]
                    fit_until = utc(b["fit_end_exclusive"])
                    if t + END <= fit_until:
                        item["fit"][key] += 1
                    elif t >= fit_until and t + END <= utc(b["valid_from"]):
                        item["calibration"][key] += 1
    for b in bundles:
        item = result[b["valid_from"]]
        for field in ("fit", "calibration"):
            require(sum(item[field].values()) == b[field + "_n"], "Wrong support catalogue")
    return result


@lru_cache(maxsize=1)
def catalogue_data():
    return read(COVERAGE, "3732b7a8330683966d1a91b2a15e4ea2d09dfcdb2b28b26eedc6d4eb625b5185")


@lru_cache(maxsize=1)
def recent_mapping():
    return load_snapshot()["calibration"]


def annotate(prefix, result, *, risk=False):
    """Output support counts, not a renormalized probability or a trading instruction."""
    result.update(execution_allowed=False, availability_at_decision_verified=False)
    if "p_positive_mark" not in result:
        return result
    params = prefix["launch"]["parameters"]
    values = dict(reserve_ton=params["beta"] / TON, raised_ton=0, base_fee_bps=params["base_fee_bps"])
    k = market_key(values)
    support = catalogue_data()[result["valid_from"]]
    fit_n = support["fit"].get(k, 0)
    cal_n = support["calibration"].get(k, 0)
    result["curve_support"] = dict(
        base_fee_bps=params["base_fee_bps"],
        initial_virtual_ton=values["reserve_ton"],
        same_fee_and_virtual_ton_fit=fit_n,
        same_fee_and_virtual_ton_calibration=cal_n,
        unseen_in_fit=(fit_n == 0),
    )
    if risk:
        require(
            prefix["launch"]["activation_utc"] >= utc(AVAILABLE),
            "Risk snapshot requires activation on or after December 28 UTC",
        )
        require(
            result["valid_from"] != AVAILABLE and result["model_sha256"] == load_model()[1],
            "Risk snapshot is defined only for the original quote model",
        )
        model = recent_mapping().get(k)
        risk_score = result["p_loss20_or_unavailable"]
        result["risk_diagnostic"] = dict(
            snapshot_utc=iso(utc(AVAILABLE)),
            mature_examples=model["n"] if model else 0,
            method=model["method"] if model else "no_examples",
            p_loss20_or_unavailable=None
            if risk_score is None
            else adjusted(risk_score, result["p_positive_mark"], model),
            status_unchanged=True,
        )
    return result


if __name__ == "__main__":
    records_by_curve = catalogue()
    if COVERAGE.exists():
        require(read(COVERAGE) == records_by_curve, "Altered support counts")
    else:
        save(COVERAGE, records_by_curve)
    print("Verified TON curve parameter counts")
