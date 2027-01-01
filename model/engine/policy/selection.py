"""Frozen local V2 heads. No input other than the validated 15 s prefix and prior state."""

from __future__ import annotations

import math

from model.engine.baseline import consistency
from model.engine.baseline import outcomes as heads
from model.engine.baseline import scoring as base
from model.engine.common.artifacts import TON, require
from model.engine.features import liquidity
from model.engine.pricing import costs, execution

SCHEMA = "ton-uranus-v31-v2"
CUTOFF = 1_798_502_400
REFUSAL = 388735
BUDGET_MS = 40
PARTS = (
    ("curve", len(execution.SHOCK)),
    ("event_odds", len(execution.BASE)),
    ("flow", len(execution.probabilities.FLOW)),
    ("timing", len(execution.TIMING)),
    ("history", len(execution.COHORT)),
)


def decompose(x, weights, prior, score):
    """Additive contributions to the point estimate, not causal explanations."""
    terms = [
        coefficient * feature for coefficient, feature in zip(weights, x, strict=True)
    ]
    row = {"posterior": prior}
    start = 0
    for name, width in PARTS:
        row[name] = math.fsum(terms[start : start + width])
        start += width
    require(start == len(terms), "Unexpected dimension")
    row["clipping"] = score - prior - math.fsum(terms)
    require(abs(math.fsum(row.values()) - score) < 1e-12, "Contribution parity")
    return row


def compute(models, parts, j, v):
    amount = execution.SIZES[j]
    features = execution.signals(parts, amount, v)
    roi_adjustment = heads.delta(models["cash"], features)
    prior_roi = heads.base_cash(models["payout_table"], v, j)
    roi = heads.money(models["payout_table"], v, j, roi_adjustment)
    flat_roi, prior_risk, _, risk_features = liquidity.raw_vector(parts, amount)
    risk_adjustment = costs.apply(models["stress20"], risk_features, amount)
    loss_probability = heads.shifted(prior_risk, risk_adjustment)
    require(
        -1 - costs.COST / amount <= roi <= 1
        and 0 < loss_probability < 1
        and all(map(math.isfinite, (roi, loss_probability, flat_roi, risk_adjustment))),
        "Forecast out of bounds",
    )
    lower_bound, upper_bound = consistency.limits(roi, loss_probability, amount)
    return {
        "stake_nanoton": amount,
        "expected_capped_roi": roi,
        "expected_capped_pnl_ton": roi * amount / TON,
        "p_stressed_loss20": loss_probability,
        "flat_path_roi": flat_roi,
        "coherent": lower_bound <= upper_bound,
        "roi_components": decompose(features, models["cash"]["w"], prior_roi, roi),
    }


def decision(scores):
    """Prefer the smaller stake on ties and skip nonpositive estimates."""
    eligible = [
        profile
        for profile in scores.values()
        if profile is not None and profile["coherent"]
    ]
    if not eligible:
        return {
            "state": "abstain",
            "reason": "no_usable_profile",
            "stake_nanoton": None,
        }
    choice = max(
        eligible,
        key=lambda candidate: (
            candidate["expected_capped_roi"],
            -candidate["stake_nanoton"],
        ),
    )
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
        px["launch"]["activation_utc"] >= CUTOFF
        and set(profiles) == set(execution.KEYS),
        "Input before cutoff or missing amount",
    )
    parts = None
    estimates = {}
    for stake_index, stake_key in enumerate(execution.KEYS):
        row = profiles[stake_key]
        require(
            row["stake_nanoton"] == int(stake_key)
            and row["status"] in ("ok", "blocked", "unavailable"),
            "Invalid amount or state",
        )
        if row["status"] != "ok":
            require(row["events"] is None, "Closed profile with events")
            estimates[stake_key] = None
            continue
        if parts is None:
            parts = execution.common(px, roles)
        event_probabilities = [row["events"][name] for name in base.EVENTS]
        estimates[stake_key] = compute(models, parts, stake_index, event_probabilities)
    return estimates, decision(estimates)
