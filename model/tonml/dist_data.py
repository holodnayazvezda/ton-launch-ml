"""One shared feature map for the ordinary 60 s forecast and older training examples."""

from __future__ import annotations

import math

from .core import HOME, OBSERVE, digest, read, require
from .mark_plan import COST, HOLD, LAG, STAKE
from .mark_runtime import TABLES
from .market import COMPACT, market_features, market_inputs

BASE = HOME / "distribution"
TABLE = BASE / "states.parquet"
PREPARED = BASE / "prepared.json"
PLAN = "43a6f8943b55d1a69c2cb979c6ceb3e8f1f602cd173a0fe655d644a992c72238"
AGES = (60, 120, 240, 480, 720, 1080, 1500)
FEES = (10, 25, 50, 100, 200, 300, 500, 1000)
EXISTING = COMPACT + (
    "reserve_momentum",
    "last_30_return",
    "required_credit_ton",
    "first_block_fraction",
    "buy_hhi",
    "largest_position",
    "late_fresh_spend_ton",
    "requester_share",
    "idle_seconds",
    "requester_gone",
    "matched_in_minute",
    "first_trade_delay",
    "simultaneous_share",
    "realized_volatility",
    "largest_late_fraction",
)
EXTRA = (
    "anchor_age",
    "recent_turnover",
    "recent_net",
    "recent_owners",
    "recent_buyers",
    "recent_new_buyers",
    "recent_seconds",
    "recent_owner_weight",
    "recent_log_return",
    "recent_gap",
    "recent_external_buy",
)
FEATURES = EXISTING + EXTRA


def plan():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["v2_inputs_sha256"] == digest(TABLES / "index.json")
        and tuple(doc["fees_bps"]) == FEES
        and tuple(doc["scenarios"]["augmented"]) == AGES
        and doc["scenarios"]["minute"] == [OBSERVE]
        and (
            doc["decision"],
            doc["entry_lag"],
            doc["hold"],
            doc["stake_nanoton"],
            doc["extra_cost_nanoton"],
        )
        == (OBSERVE, LAG, HOLD, STAKE, COST),
        "Changed distribution experiment",
    )
    return doc


def combined(x, launch, events, at):
    require(at in AGES, "Unsupported age")
    start = at - OBSERVE
    t0 = launch["activation_utc"]
    prior = set()
    owners = set()
    buyers = set()
    seconds = set()
    buys = sells = largest = outside = recent = 0
    wallets = {}
    p = launch["parameters"]
    y = y0 = p["beta"]
    u = u0 = p["alpha"]
    last = 0
    for e in events:
        t = e["event_utc"] - t0
        require(
            0 <= t < at and t >= last and e["account"] == launch["account"], "Observation outside prefix"
        )
        last = t
        y = p["beta"] + e["raised_funds_nanoton"]
        u = p["alpha"] - e["circulating_supply_raw"]
        a = e["trader"].upper()
        if t < start:
            y0, u0 = y, u
            prior.add(a)
            continue
        owners.add(a)
        seconds.add(t)
        q = e["quote_nanoton"]
        recent += 1
        if e["side"] == "buy":
            buyers.add(a)
            buys += q
            outside += q if a != launch["request_sender"] else 0
            wallets[a] = wallets.get(a, 0) + q
            largest = max(largest, wallets[a])
        else:
            sells += q
    require(min(y, y0, u, u0) > 0, "Invalid virtual reserves")
    extra = (
        at,
        (buys + sells) / y0,
        (y - y0) / y0,
        len(owners),
        len(buyers),
        len(buyers - prior),
        len(seconds),
        largest / max(buys, 1),
        math.log(y * u0 / (u * y0)),
        at - last if recent else OBSERVE,
        outside / y0,
    )
    require(len(extra) == len(EXTRA), "Invalid distribution input count")
    row = {k: float(x[k]) for k in EXISTING}
    row.update({k: float(v) for k, v in zip(EXTRA, extra, strict=True)})
    require(all(math.isfinite(v) for v in row.values()), "Bad distribution input")
    return row


def build(launch, prefix, at):
    require(at in AGES, "Unknown training age")
    normalized = []
    for e in prefix:
        t = e["age_seconds"]
        require(
            0 <= t < at and launch["activation_utc"] + t == e["event_utc"], "Unclosed training prefix"
        )
        normalized.append(dict(e, age_seconds=t * OBSERVE // at))
    x = market_features(launch, normalized)
    if x["graduated_60s"] or x["no_entry"]:
        return None
    return combined(x, launch, prefix, at)


def infer(payload):
    x = market_inputs(payload)
    if x["graduated_60s"] or x["no_entry"]:
        return x, None
    return x, combined(x, payload["launch"], payload["events"], OBSERVE)


def friction(fee):
    require(type(fee) is int and fee in FEES, "Unsupported curve fee")
    return (STAKE * 10000 // (10000 + fee)) * 10000 // (10000 + fee)
