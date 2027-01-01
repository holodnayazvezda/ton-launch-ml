"""Frozen local V2 heads. No input other than the validated 15 s prefix and prior state."""

from __future__ import annotations

import math

import ton_final_core as base
from tonml.core import TON, require

from . import consistency, heads
from . import economics as e
from . import market as m
from . import structure as s

SCHEMA = "ton-uranus-v31-v2"
CUTOFF = 1_798_502_400
REFUSAL = 388735
BUDGET_MS = 40
PARTS = (
    ("curve", len(m.SHOCK)),
    ("event_odds", len(m.BASE)),
    ("flow", len(m.fm.FLOW)),
    ("timing", len(m.TIMING)),
    ("history", len(m.COHORT)),
)


def decompose(x, weights, prior, score):
    """Additive contributions to the point estimate, not causal explanations."""
    terms = [w * f for w, f in zip(weights, x, strict=True)]
    row = {"posterior": prior}
    k = 0
    for name, n in PARTS:
        row[name] = math.fsum(terms[k : k + n])
        k += n
    require(k == len(terms), "Unexpected dimension")
    row["clipping"] = score - prior - math.fsum(terms)
    require(abs(math.fsum(row.values()) - score) < 1e-12, "Contribution parity")
    return row


def compute(models, parts, j, v):
    amount = m.SIZES[j]
    x = m.signals(parts, amount, v)
    delta = heads.delta(models["cash"], x)
    orig = heads.base_cash(models["payout_table"], v, j)
    roi = heads.money(models["payout_table"], v, j, delta)
    static, offset, _, raw = s.raw_vector(parts, amount)
    correction = e.apply(models["stress20"], raw, amount)
    tail = heads.shifted(offset, correction)
    require(
        -1 - e.COST / amount <= roi <= 1
        and 0 < tail < 1
        and all(map(math.isfinite, (roi, tail, static, correction))),
        "Forecast out of bounds",
    )
    lo, hi = consistency.limits(roi, tail, amount)
    return {
        "stake_nanoton": amount,
        "expected_capped_roi": roi,
        "expected_capped_pnl_ton": roi * amount / TON,
        "p_stressed_loss20": tail,
        "flat_path_roi": static,
        "coherent": lo <= hi,
        "roi_components": decompose(x, models["cash"]["w"], orig, roi),
    }


def decision(scores):
    ok = [p for p in scores.values() if p is not None and p["coherent"]]
    if not ok:
        return {
            "state": "abstain",
            "reason": "no_usable_profile",
            "stake_nanoton": None,
        }
    choice = max(ok, key=lambda r: (r["expected_capped_roi"], -r["stake_nanoton"]))
    if choice["expected_capped_roi"] <= 0.0:
        return {
            "state": "skip",
            "reason": "nonpositive_estimate",
            "stake_nanoton": None,
        }
    return {
        "state": "watch",
        "reason": "positive_estimate",
        "stake_nanoton": choice["stake_nanoton"],
    }


def estimate(models, roles, px, profiles):
    require(
        px["launch"]["activation_utc"] >= CUTOFF and set(profiles) == set(m.KEYS),
        "Input before cutoff or missing amount",
    )
    parts = None
    estimates = {}
    for j, k in enumerate(m.KEYS):
        row = profiles[k]
        require(
            row["stake_nanoton"] == int(k)
            and row["status"] in ("ok", "blocked", "unavailable"),
            "Invalid amount or state",
        )
        if row["status"] != "ok":
            require(row["events"] is None, "Closed profile with events")
            estimates[k] = None
            continue
        if parts is None:
            parts = m.common(px, roles)
        v = [row["events"][name] for name in base.EVENTS]
        estimates[k] = compute(models, parts, j, v)
    return estimates, decision(estimates)
