"""Portable shared-leaf distribution of TON quotes and implementation of the common cash scenarios."""

from __future__ import annotations

import math
import struct
from hashlib import sha256
from pathlib import Path

from .core import OBSERVE, TON, digest, encode, iso, read, require, utc
from .dist_data import BASE, FEATURES, FEES, PLAN, friction, infer, plan
from .mark_plan import ALERT, COST, HOLD, LAG, STAKE
from .score import compress

OUTPUTS = (
    "p_positive_mark",
    "p_gain20",
    "p_double",
    "p_loss20_or_unavailable",
    "p_unavailable",
    "p_activity",
    "estimated_capped_net_ton",
)
RELEASE = BASE / "release"
FUTURE = BASE / "future"
N_TREES = 64
POOL = 0.01
SIZE = STAKE / TON
TOTAL = (STAKE + COST) / TON


def transform(x):
    # sklearn uses float32 even if its input is supplied as double.
    return [struct.unpack("<f", struct.pack("<f", compress(float(x[k]))))[0] for k in FEATURES]


def distribution_point(net, active, source_fee, target_fee):
    """Apply one observation to a given fee. The unknown state never becomes a numeric price."""
    require(active in (0, 1), "Invalid activity")
    if net is not None:
        proceeds = net + STAKE + COST
        require(type(net) is int and proceeds > 0, "Invalid gross cash")
        gross = proceeds * friction(target_fee) // friction(source_fee)
        net = gross - STAKE - COST
    value = -STAKE - COST if net is None else min(net, STAKE)
    require(active or value <= 0, "A static curve cannot deliver a positive round trip")
    return (
        int(value > 0),
        int(5 * value >= STAKE),
        int(value >= STAKE),
        int(5 * value <= -STAKE),
        int(net is None),
        int(active),
        value / TON,
    )


def validate(raw):
    p, g, d, r, u, a, v = raw
    eps = 1e-10
    require(
        all(math.isfinite(x) for x in raw)
        and 0 <= d <= g <= p <= a <= 1 + eps
        and 0 <= u <= r <= 1 + eps
        and p + r <= 1 + eps,
        "Incoherent probability mass",
    )
    # Extrema under the same disjoint bins, including the missing-price penalty.
    low = -TOTAL * r - SIZE * 0.2 * (1 - p - r) + SIZE * (0.2 * (g - d) + d)
    high = SIZE * (0.2 * (p - g) + g - 0.2 * (r - u)) - TOTAL * u
    require(low - eps <= v <= high + eps, "Inconsistent capped value")
    return dict(zip(OUTPUTS, raw, strict=True))


def path(tree, vector):
    i = 0
    for _ in range(len(tree)):
        step = tree[i]
        if len(step) == 1:
            return step[0]
        j, threshold, left, right = step
        i = left if vector[j] <= threshold else right
    raise ValueError("Nonterminating tree")


def predict_row(x, model):
    fee = int(x["base_fee_bps"])
    require(fee in FEES and len(model["trees"]) == N_TREES, "No support by fee")
    values = transform(x)
    require(all(math.isfinite(v) for v in values), "Bad distribution inputs")
    index = FEES.index(fee)
    conditional = [path(tree, values)[index] for tree in model["trees"]]
    pooled = model["pool"][index]
    out = []
    for j in range(len(OUTPUTS)):
        v = (1 - POOL) * math.fsum(r[j] for r in conditional) / N_TREES + POOL * pooled[j]
        if j < len(OUTPUTS) - 1:
            require(-1e-12 <= v <= 1 + 1e-12, "Out-of-bounds probability")
            v = min(1.0, max(0.0, v))
        out.append(v)
    return validate(out)


def status(pred):
    if pred["p_positive_mark"] < ALERT:
        return "skip"
    return "watch_positive_estimate" if pred["estimated_capped_net_ton"] > 0 else "watch"


def load(folder=None):
    spec = plan()
    out = Path(folder or FUTURE)
    doc = read(out / "fit.json")
    model = read(out / "model.json", doc["weights"])
    require(
        doc["plan"] == model["plan"] == PLAN
        and doc["runtime"] == digest(Path(__file__))
        and model["ages"] == spec["scenarios"][model["variant"]]
        and model["cutoff"] == doc["cutoff"] >= utc("2026-10-01")
        and model["available"] <= model["cutoff"]
        and tuple(model["features"]) == FEATURES
        and tuple(model["fees"]) == FEES
        and tuple(model["outputs"]) == OUTPUTS
        and len(model["trees"]) == N_TREES
        and model["pool_mass"] == POOL,
        "Different shared-leaf model",
    )
    return model, doc["weights"]


def forecast(payload, model, sha):
    x, inputs = infer(payload)
    require(x["t0"] >= model["cutoff"], "Activation before outcome model cutoff")
    info = dict(
        model="distribution_" + model["variant"],
        model_sha256=sha,
        valid_from=iso(model["cutoff"]),
        jetton=x["jetton"],
        decision_utc=iso(x["t0"] + OBSERVE),
        prefix_sha256=sha256(encode(payload)).hexdigest(),
        stake_ton=SIZE,
        extra_cost_ton=COST / TON,
        entry_lag_seconds=LAG,
        hold_seconds=HOLD,
        curve_cap_ton=None if x["graduated_60s"] else x["curve_cap_ton"],
        buyers=x["buyers"],
        trades=x["trades"],
        buy_ton=x["buy_ton"],
        base_fee_bps=x["base_fee_bps"],
        model_launches=model["launches"],
        training_rows=model["n"],
        mode="experimental_marks_only",
        execution_allowed=False,
        availability_at_decision_verified=False,
    )
    if inputs is None or x["base_fee_bps"] not in FEES:
        return dict(
            **info,
            status="unavailable",
            reason="blocked_curve" if inputs is None else "unsupported_fee",
            **dict.fromkeys(OUTPUTS),
        )
    pred = predict_row(inputs, model)
    return dict(**info, **pred, status=status(pred))
