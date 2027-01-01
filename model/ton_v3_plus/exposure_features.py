"""Age-80 execution inventory. This is not a wallet or transfer ledger."""

from __future__ import annotations

import math
from collections import defaultdict

from tonml.core import require

FIELDS = (
    "zero_supply",
    "log_holders",
    "log_active_external",
    "creator_open",
    "issuer_share",
    "external_largest",
    "concentration",
    "imbalance",
    "log_reserve",
    "float_share",
    "loss_of_inventory",
    "external_flat_share",
    "issuer_flat_share",
    "weighted_age",
    "external_weighted_age",
    "recent_holder_share",
    "recency_any",
    "last_sale",
    "since_last_sale",
    "log_active_time",
    "withdrawal_fraction",
    "recent_flow",
    "recent_turnover",
)


def expand(launch, events):
    t0 = launch["activation_utc"]
    issuer = launch["request_sender"].upper()
    p = launch["parameters"]
    amt, buy, last = defaultdict(int), defaultdict(int), {}
    circulating = raised = active = inflow = 0
    prev_time = lt = 0
    recent = turnover = 0.0
    last_sale = None
    for v in events:
        age = v["event_utc"] - t0
        amount = v["jetton_raw"]
        require(
            type(amount) is int
            and amount > 0
            and prev_time <= age < 80
            and v["transaction_lt"] > lt
            and v["side"] in ("buy", "sell")
            and v["account"].upper() == launch["account"].upper(),
            "Input outside [0,80)",
        )
        trader = v["trader"].upper()
        active += int(age != prev_time or lt == 0)
        prev_time, lt = age, v["transaction_lt"]
        purchase = v["side"] == "buy"
        change = amount if purchase else -amount
        circulating += change
        amt[trader] += change
        delta = v["raised_funds_nanoton"] - raised
        raised += delta
        require(
            circulating == v["circulating_supply_raw"]
            and (delta > 0) == purchase
            and delta != 0
            and 0 <= circulating < p["on_sell_supply"]
            and raised >= 0,
            "Ledger mismatch",
        )
        if purchase:
            last[trader] = age
            buy[trader] += amount
            inflow += delta
        else:
            last_sale = age
        decay = math.exp(-(80 - age) / 12)
        recent += decay * delta
        turnover += decay * abs(delta)
    require(
        sum(amt.values()) == circulating
        and raised <= inflow
        and p["base_fee_bps"] == 300,
        "Invalid pool",
    )
    open_amount = {k: n for k, n in amt.items() if n > 0}
    total = sum(open_amount.values())
    ext = {k: n for k, n in open_amount.items() if k != issuer}
    other = sum(ext.values())
    owns = open_amount.get(issuer, 0)
    denom = max(1, total)
    cost = sum(buy.values())
    cob = buy.get(issuer, 0)
    active_age = sum(n * (80 - last[k]) for k, n in open_amount.items()) / (80 * denom)
    ext_age = sum(n * (80 - last[k]) for k, n in ext.items()) / (80 * max(1, other))
    features = [
        float(circulating == 0),
        math.log1p(len(open_amount)),
        math.log1p(len(ext)),
        float(owns > 0),
        owns / denom,
        max(ext.values(), default=0) / denom,
        sum(n * n for n in open_amount.values()) / (denom * denom),
        (total - circulating) / denom,
        math.log1p(raised / 1e9),
        circulating / p["on_sell_supply"],
        (cost - total) / max(1, cost),
        (cost - cob - other) / max(1, cost - cob),
        (cob - owns) / max(1, cob),
        active_age,
        ext_age,
        sum(n for k, n in open_amount.items() if last[k] >= 60) / denom,
        (80 - prev_time) / 80,
        float(last_sale is not None and last_sale == prev_time),
        (80 - last_sale) / 80 if last_sale is not None else 1.0,
        math.log1p(active),
        (inflow - raised) / max(1, inflow),
        math.asinh(recent / 1e9),
        math.log1p(turnover / 1e9),
    ]
    require(
        len(features) == len(FIELDS) and all(math.isfinite(v) for v in features),
        "State features",
    )
    return features
