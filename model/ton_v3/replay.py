"""Recompute forecasts from raw prefixes before comparing with supplied simulation labels."""

from __future__ import annotations

import json
import math
import time
from collections import Counter

import ton_final_batch as batch
from ton_v2 import journal, market, release
from tonml.core import digest, encode, read, require

from . import api, evidence, forest, grade, pins

ROOT = forest.ROOT / "validation"
COHORTS = ("archival", "post_freeze")


def same(actual, expected):
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and set(actual) == set(expected),
            "Different output keys",
        )
        for key in expected:
            same(actual[key], expected[key])
    elif isinstance(expected, list):
        require(isinstance(actual, list), "Changed score format")
        for x, y in zip(actual, expected, strict=True):
            same(x, y)
    elif type(expected) is float:
        require(
            type(actual) is float
            and math.isclose(actual, expected, rel_tol=1.0e-10, abs_tol=1.0e-12),
            "Forecast drift",
        )
    else:
        require(
            type(actual) is type(expected) and actual == expected, "Changed forecast"
        )


def checked_rows(path, pin):
    require(path == path.resolve() and digest(path) == pin, "Modified validation data")
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def compare(row, ref):
    require(
        row["matched_expected_sha256"]
        and not row["execution_allowed"]
        and not row["v3"]["execution_allowed"]
        and not ref["execution_allowed"]
        and row["v3"]["sha256"] == pins.BUNDLE == ref["v3"]["sha256"]
        and row["v2"]["sha256"] == ref["model"] == release.BUNDLE
        and row["t0"] == ref["t0"]
        and row["token_sha256"] == ref["token"]
        and row["prefix_sha256"] == ref["prefix"]
        and row["trades"] == ref["orders"]
        and row["transactions"] == ref["count"]
        and row["status"] in ("closed", "observed"),
        "Input mismatch",
    )
    for field in ("policy", "weights_precede_launch", "by_nanoton"):
        same(row["v3"][field], ref["v3"][field])
    same(row["v2"]["policy"], ref["policy"])
    require(
        set(ref["scores"]) == set(ref["outcomes"]) == set(market.KEYS), "Profile count"
    )
    for k, item in ref["scores"].items():
        old = row["v2"]["by_nanoton"][k]
        y = ref["outcomes"][k]
        if item is None:
            require(
                y is None and old is None and row["v3"]["by_nanoton"][k] is None,
                "Closed profile",
            )
            continue
        require(
            y is not None
            and old is not None
            and 0 <= y["event"] <= 6
            and type(y["pnl"]) is int
            and (y["pnl"] > 0) == y["positive"]
            and (5 * y["pnl"] <= -int(k)) == y["tail"]
            and min(1.0, y["pnl"] / int(k)) == y["target"],
            "Outcome inconsistency",
        )
        same(row["profiles"][k]["min_out_raw"], item["proposal_min"])
        same(
            [row["profiles"][k]["events"][e] for e in release.core.EVENTS], item["law"]
        )
        same(old["expected_capped_roi"], item["roi"])
        same(old["p_stressed_loss20"], item["risk"])


def verify_one(group, pin, model, observed):
    require(group in COHORTS and pin, "Missing validation cohort")
    base = ROOT / group
    doc = read(base / "manifest.json", pin)
    require(
        doc["model"] == pins.BUNDLE
        and doc["group"] == group
        and not doc["execution_allowed"],
        "Wrong model",
    )
    inputs = checked_rows(base / "jobs.jsonl", doc["jobs"])
    truth = checked_rows(base / "reference.jsonl", doc["reference"])
    times = []
    counts = Counter()
    for task, rec in zip(inputs, truth, strict=True):
        ident, readset = batch._parse(encode(task), base)
        require(
            ident == rec["id"] and len(readset) == 1 and rec["token"] not in observed,
            "Duplicated example",
        )
        observed.add(rec["token"])
        t = time.perf_counter_ns()
        row = model(readset)
        times.append(time.perf_counter_ns() - t)
        compare(row, rec)
        counts[rec["window"]] += 1
        require(
            rec["v3"]["weights_precede_launch"] == (group == "post_freeze"),
            "Unexpected time period",
        )
    require(
        dict(counts) == doc["counts"] and len(observed) >= len(inputs) == doc["n"],
        "Lost examples",
    )
    scores = grade.stats(truth)
    same(scores, doc["scores"])
    return {
        "scores": scores,
        "times_ms": journal.summary_ms(times),
        "n_profiles": sum(v is not None for r in truth for v in r["scores"].values()),
        "windows": doc["windows"],
    }


def verify():
    require(evidence.REPLAY and evidence.REPORT, "Unpublished checks")
    doc = read(ROOT / "manifest.json", evidence.REPLAY)
    report = read(forest.ROOT / "blind/report.json", evidence.REPORT)
    require(
        doc["model"] == pins.BUNDLE
        and doc["report"] == evidence.REPORT
        and not doc["execution_allowed"],
        "Unbound replay",
    )
    observed = set()
    model = api.Predictor(preload=True)
    windows = {}
    checks = {}
    for group in COHORTS:
        item = verify_one(group, doc[group], model, observed)
        for name, state in item.pop("windows").items():
            require(name not in windows, "Duplicate validation window")
            windows[name] = state
        same(item["scores"], report[group])
        checks[group] = item
    same(windows, report["windows"])
    require(len(windows) == 19, "Wrong period count")
    return {
        "model": pins.BUNDLE,
        "verified": len(observed),
        "windows": len(windows),
        "groups": checks,
        "execution_allowed": False,
        "live_validated": False,
        "timeliness_verified": False,
    }


def describe(record):
    yield f"Прогнозы сверены по исходным страницам. Всего прогнозов {record['verified']}, проверено окон {record['windows']}."
    for title, key in (
        ("Архив за 18 часов", "archival"),
        ("Окно после фиксации", "post_freeze"),
    ):
        row = record["groups"][key]
        s = row["scores"]
        yield f"{title}   запусков {s['n']}, доступных сценариев {row['n_profiles']}, с ростом от 20% хотя бы при одной сумме {s['any_nominal20']}."
        if s["active"]:
            yield f"Brier отказа V2 → V3   {s['v2']['brier_miss']:.6f} → {s['v3']['brier_miss']:.6f}."
    yield "Расчёт использует заранее полученные исходы симуляции. Скорость их получения в сети не проверялась."
