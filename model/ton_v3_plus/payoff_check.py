"""Paired proper scores of a distribution and its state-mass update."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import distribution_replay as e
from . import grid, grid_replay, partition, payoff
from .sources import HOME, check_write

PIN = "2b92a087a56e411453f4321170e434e98f6eeb0b8ccbef4a77d3c1d28479e7fc"
OUT = HOME / "payoff"


def load():
    locked = read(OUT / "freeze.json", PIN)
    rule = read(OUT / "design.json", payoff.PLAN)
    forest = e.load()
    require(
        locked["plan"] == payoff.PLAN
        and locked["time_ns"] < rule["future"]["start"] * 10**9
        and locked["operator"] == digest(payoff.__file__)
        and locked["grid"] == grid.RULE
        and locked["grid_code"] == digest(grid.__file__)
        and locked["partition"] == digest(partition.__file__)
        and locked["model"] == forest[2],
        "Unpinned component",
    )
    return forest, grid.load(), locked["time_ns"]


def integrate(support, w, outcome):
    # CRPS of clipping both distribution and observation to a range equals
    # its integral over that range; clipping also preserves the boundary atoms.
    out = {}
    for name, left, right in (
        ("loss", -2, 0),
        ("mild_gain", 0, 0.20),
        ("tail_gain", 0.20, 1),
        ("all", -2, 1),
    ):
        out[name] = e.crps(support.clip(left, right), w, outcome.clip(left, right))
    require(
        np.max(np.abs(out["loss"] + out["mild_gain"] + out["tail_gain"] - out["all"]))
        < 1e-11,
        "CRPS integral",
    )
    return out


def describe(b, a, y):
    mask = y > 0
    pairs = []
    for selected in (mask, ~mask):
        keep = selected & np.isfinite(a) & np.isfinite(b)
        n = int(keep.sum())
        pairs.append(
            {
                "n": n,
                "undefined_conditional": int(selected.sum()) - n,
                "actual": float(y[keep].mean()) if n else None,
                "prior_mse": float(np.square(b[keep] - y[keep]).mean()) if n else None,
                "updated_mse": float(np.square(a[keep] - y[keep]).mean())
                if n
                else None,
            }
        )
    return dict(zip(("given_win", "given_nonwin"), pairs, strict=True))


def cohort(bundle, x, truth, meta, *, archived):
    n = len(x)
    require(n == len(truth) == len(meta), "Different cohorts")
    if n == 0:
        return {"n": 0, "scores": None}
    forest, baseline, _ = bundle
    model = forest[0]
    forecast = [payoff.predict(bundle, row) for row in x]
    checksum = sha256(encode(forecast)).hexdigest()
    if archived:
        locked = read(OUT / "freeze.json", PIN)
        require(
            sha256(encode(x)).hexdigest() == locked["features"]
            and checksum == locked["probabilities"],
            "Forecast changed",
        )
    old = [e.serve.weights(model, v) for v in x]
    flat = [1 / len(model["states"])] * len(model["states"])
    q = [partition.view(baseline[0], v) for v in x]
    states = np.asarray(model["states"], np.int64)
    obs = np.asarray(truth, np.int64)
    sizes = np.array(partition.SIZES, dtype=float)
    y = obs[:, :, 0] / sizes
    primary, updated, other = [], [], []
    mean_old, mean_new, mean_global = [], [], []
    scores = {}
    errors = []
    for j, k in enumerate(partition.SIZES):
        key = str(k)
        values = states[:, j, 0] / k
        actual = y[:, j]
        probs = [v[key] for v in q]
        w = np.asarray(old)
        shift = np.asarray(
            [payoff.tilted(model, p, j, a) for p, a in zip(old, probs, strict=True)]
        )
        glob = np.asarray([payoff.tilted(model, flat, j, a) for a in probs])
        expected = np.asarray([[a[f] for f in partition.FIELDS] for a in probs])
        operator = shift @ ((states[:, j, 1, None] >> np.arange(6)) & 1)
        errors.append(float(np.max(np.abs(expected - operator))))
        references = integrate(values, w, actual)
        adjusted = integrate(values, shift, actual)
        primary.append(references)
        updated.append(adjusted)
        other.append(e.crps(values, glob, actual))
        em = shift @ values
        old_m = w @ values
        global_m = glob @ values
        errors.append(
            float(np.abs(em - np.asarray([r[key]["mean"] for r in forecast])).max())
        )
        mean_old.append(old_m)
        mean_new.append(em)
        mean_global.append(global_m)

        def conditional(weights, values=values, actual=actual):
            pos = values > 0
            side = actual > 0
            a = weights @ np.maximum(values, 0)
            b = weights @ np.minimum(values, 0)
            mass = weights @ pos
            # A zero projection on one side leaves that conditional severity
            # unidentified. Return NA on that side only. The unconditional
            # forecast and every proper scoring rule retain the entire cohort.
            denom = np.where(side, mass, weights @ (~pos))
            return np.divide(
                np.where(side, a, b),
                denom,
                out=np.full_like(a, np.nan),
                where=denom > 0,
            )

        known = ~((obs[:, j, 1] & 8) > 0)
        sel = em > 0
        floors = [
            m[key]["break_even_probability_at_same_severities"]
            for m in forecast
            if m[key]["break_even_probability_at_same_severities"] is not None
        ]
        effective = [
            m[key]["effective_positives"]
            for m in forecast
            if m[key]["effective_positives"] is not None
        ]
        scores[key] = {
            "crps": e.comparison(references["all"], adjusted["all"], meta, False),
            "mse": e.comparison((old_m - actual) ** 2, (em - actual) ** 2, meta, False),
            "positive_forecasts": int(sel.sum()),
            "actual_positive": int((actual > 0).sum()),
            "actual_mean_if_positive_predicted": float(actual[sel].mean())
            if sel.any()
            else None,
            "known_n": int(known.sum()),
            "unknown": int((~known).sum()),
            "actual_mean": float(actual.mean()),
            "average_prediction": float(em.mean()),
            "highest_prediction": float(em.max()),
            "mean_on_known": float(actual[known].mean()) if known.any() else None,
            "ex_unknown_crps": e.comparison(
                references["all"][known],
                adjusted["all"][known],
                [m for m, f in zip(meta, known, strict=True) if f],
                False,
            )
            if known.any()
            else None,
            "side_mse_vs_forest": describe(conditional(w), conditional(shift), actual),
            "side_mse_vs_uniform_within_state": describe(
                conditional(glob), conditional(shift), actual
            ),
            "undefined_win_floor": len(forecast) - len(floors),
            "mean_required_win_fraction": float(np.mean(floors)) if floors else None,
            "median_effective_positive": float(np.median(effective))
            if effective
            else None,
        }
    require(max(errors) < 1e-11, "Forecast mismatch")
    v = np.asarray(mean_new).T
    outcomes = np.stack([q["all"] for q in primary], axis=1)
    revised = np.stack([q["all"] for q in updated], axis=1)
    effect = (revised - outcomes).mean(1)
    _, idx = np.unique([r[1] for r in meta], return_inverse=True)
    total = np.bincount(idx, weights=effect)
    sizes = np.bincount(idx)
    delta = None
    if len(sizes) > 1:
        leave = (effect.sum() - total) / (len(idx) - sizes)
        delta = [float(leave.min()), float(leave.max())]
    integration = {
        term: e.comparison(
            np.stack([z[term] for z in primary], 1),
            np.stack([z[term] for z in updated], 1),
            meta,
            archived,
        )
        for term in ("all", "loss", "mild_gain", "tail_gain")
    }
    return {
        "n": n,
        "issuers": len(sizes),
        "max_marginal_or_mean_error": max(errors),
        "comparisons_vs_forest": integration,
        "max_mean": float(v.max()),
        "positive_forecasts": int((v.max(1) > 0).sum()),
        "mse_vs_forest": e.comparison(
            (np.asarray(mean_old).T - y) ** 2, (v - y) ** 2, meta, archived
        ),
        "mse_vs_uniform_states": e.comparison(
            (np.asarray(mean_global).T - y) ** 2, (v - y) ** 2, meta, archived
        ),
        "crps_vs_uniform_states": e.comparison(
            np.asarray(other).T, revised, meta, archived
        ),
        "leave_one_issuer_delta_range": delta,
        "forecast_checksum": checksum,
        "by_size": scores,
    }


def check(sample):
    bundle = load()
    retrospective = sample == "record"
    rule = read(OUT / "design.json", payoff.PLAN)
    aux = e.OUT
    if retrospective:
        from . import distribution_view

        report = distribution_view.report()
        x = [v for v, _ in grid_replay.inputs()[1]]
        body = (aux / "outcomes.json.gz").read_bytes()
        dest = OUT / "report.json"
    else:
        smoke = sample == "smoke"
        report = read(aux / ("smoke/report.json" if smoke else "future.json"))
        require(
            report["smoke"] == smoke
            and (smoke or report["slots"] == rule["future"]["slots"]),
            "Different holdout",
        )
        body = (aux / ("smoke" if smoke else "post") / "outcomes.json.gz").read_bytes()
        dest = OUT / ("replay_smoke.json" if smoke else "future.json")
        x = json.loads(gzip.decompress(body))["x"]
    require(
        report["receipt"] == e.PIN and sha256(body).hexdigest() == report["outcomes"],
        "Source mismatch",
    )
    payload = json.loads(gzip.decompress(body))
    with threadpool_limits(limits=1):
        metrics = cohort(
            bundle, x, payload["states"], payload["meta"], archived=retrospective
        )
    require(metrics["n"] == report["results"]["n"], "Lost cases")
    if metrics["n"]:
        ref = metrics["comparisons_vs_forest"]["all"]["reference"]
        require(
            abs(ref - report["results"]["crps"]["model"]) < 1e-12, "Incorrect baseline"
        )
    doc = {
        "sample": sample,
        "freeze": PIN,
        "code": digest(__file__),
        "outcomes": report["outcomes"],
        "results": metrics,
        "execution_allowed": False,
        "training": False,
        "promotion": False,
        "explanation": "Hypothetical net mean and required win fraction assume conditional magnitudes fixed. No order placement or selected rule. Same launches across models.",
    }
    return dest, doc


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    p = argparse.ArgumentParser()
    p.add_argument("sample", choices=("record", "future", "smoke"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    file, doc = check(args.sample)
    if args.verify:
        require(
            digest(file) == sha256(encode(doc, pretty=True)).hexdigest(), "Result drift"
        )
        print("verified", digest(file))
    else:
        print(check_write(file, encode(doc, pretty=True)))
    r = doc["results"]
    if r["n"]:
        print(
            r["comparisons_vs_forest"]["all"],
            r["mse_vs_forest"]["reduction_pct"],
            r["max_mean"],
        )
    else:
        print("no eligible launches")
