"""Inputs for the first closed second. Nothing later may reach the feature map."""

from __future__ import annotations

import numpy as np

from model.engine.common.artifacts import TON, require
from model.engine.features import orders
from model.engine.features.positions import context, state
from model.engine.pricing.execution import SIZES
from model.engine.pricing.quotes import CAP
from model.engine.pricing.reserves import STRESS

CHANNELS = (
    "buy_count",
    "sell_count",
    "buy_nt",
    "sell_nt",
    "issuer_buy_nt",
    "issuer_sell_nt",
    "external_buy_nt",
    "external_sell_nt",
    "new_external_buyers",
    "repeat_external_buys",
    "new_external_sellers",
    "external_sell_count",
    "external_buy_count",
    "max_buy_nt",
    "buy_requests",
    "sell_requests",
    "buy_requested_nt",
    "failed_buy_count",
    "failed_sell_count",
    "failed_buy_nt",
    "aborted_count",
    "creator_claim",
    "affiliate_count",
    "other_count",
    "seed_nt",
    "raised_nt",
    "price_ratio",
    "graduated",
)


def vector(activity_row, quotes):
    """Reproduce the trained 176-column layout with a single observation.

    The full and recent horizons coincide at one second. Their columns must
    remain in both positions because different splits refer to each block.
    """
    require(activity_row.shape == (28,) and quotes.shape == (33,), "Opening dimensions")
    row = {
        name: value / TON if name.endswith("_nt") else value
        for name, value in zip(CHANNELS, activity_row, strict=True)
    }

    def ratio(a, b):
        return a / b if b > 0 else 0.0

    buys, sells = row["buy_nt"], row["sell_nt"]
    outside_buys, outside_sells = row["external_buy_nt"], row["external_sell_nt"]
    summary = [
        *row.values(),
        ratio(buys - sells, buys + sells),
        # Denominator includes the creator, as in the fitted flow imbalance.
        ratio(outside_buys - outside_sells, buys + sells),
        ratio(outside_buys, buys),
        ratio(row["issuer_sell_nt"], sells),
        ratio(row["new_external_buyers"], row["buy_count"] + row["sell_count"]),
        ratio(
            row["failed_buy_count"] + row["failed_sell_count"],
            row["buy_requests"] + row["sell_requests"],
        ),
        ratio(row["failed_buy_nt"], row["buy_requested_nt"]),
        row["max_buy_nt"],
        row["new_external_buyers"],
        row["external_buy_count"],
        row["failed_buy_count"],
        ratio(row["issuer_buy_nt"], buys),
    ]
    arrivals = []
    for field in (
        "buy_count",
        "sell_count",
        "external_buy_nt",
        "new_external_buyers",
        "external_buy_count",
        "failed_buy_count",
        "creator_claim",
    ):
        value = row[field]
        # Count, first and last offsets (1 means absent), then peak.
        arrivals.extend([value > 0, value <= 0, value <= 0, value])

    price = np.log(row["price_ratio"])
    movement = [price, 0, price, price, price**2, price, price]
    features = np.array(
        [*quotes, *summary, *summary, *row.values(), *arrivals, *movement], dtype="f"
    )
    require(
        features.shape == (176,) and np.isfinite(features).all(), "Opening features"
    )
    return features


def project(view):
    launch = view["prefix"]["launch"]
    events = view["prefix"]["events"]
    requests, _ = orders.from_view(view)
    flow = activity(launch, events, requests)
    quotes, eligible = quote_fields(launch, events)
    return vector(flow, quotes), eligible


def quote_fields(launch, events):
    """Instantaneous curve, before any subsequent market activity."""
    p = launch["parameters"]
    start = launch["activation_utc"]
    issuer = launch["request_sender"].upper()
    buys = {}
    sellers = set()
    for event in events:
        require(
            event["event_utc"] == start, "Future execution used in activation features"
        )
        owner = event["trader"].upper()
        if owner == issuer:
            continue
        if event["side"] == "buy":
            buys[owner] = buys.get(owner, 0) + event["quote_nanoton"]
        else:
            sellers.add(owner)
    external = sum(buys.values())
    signal = state(dict(launch=launch, events=events))
    cols = [
        p["base_fee_bps"],
        p["beta"] / TON,
        p["raising_funds"] / TON,
        p["on_sell_supply"] / p["alpha"],
        signal["r60"] / p["raising_funds"],
        signal["s60"] / p["on_sell_supply"],
        max(buys.values(), default=0) / max(1, external),
        sum(z * z for z in buys.values()) / max(1, external**2),
        len(buys.keys() & sellers) / max(1, len(buys)),
    ]
    eligible = []
    for stake in SIZES:
        allowed, tokens, reserve, credit, ((minimum, visible, blocked),) = context(
            signal, stake, (CAP,)
        )
        if not allowed:
            cols.extend([0.0] * 6)
            eligible.append(False)
            continue
        held = tokens * credit // (reserve + credit)
        gross = (reserve + credit) * held // tokens
        sold = gross * 10000 // (10000 + p["base_fee_bps"])
        require(
            held > 0
            and sold > 0
            and minimum > 0
            and (held >= minimum) == visible
            and not (visible and blocked),
            "Activation price",
        )
        cols.extend(
            (
                visible,
                not blocked,
                held / minimum - 1.0,
                stake * tokens / (held * reserve) - 1.0,
                held / p["on_sell_supply"],
                (sold - stake - STRESS) / stake,
            )
        )
        eligible.append(not blocked)
    require(np.isfinite(cols).all(), "Non-finite quote")
    return np.array(cols, dtype="f8"), np.array(eligible, dtype=bool)


def activity(launch, events, requests):
    """Exactly the first settlement second, including failed orders and their principal."""
    start = launch["activation_utc"]
    p = launch["parameters"]
    issuer = launch["request_sender"].upper()
    row = dict.fromkeys(CHANNELS, 0)
    require(requests and requests[0].op == "init", "Missing creation record")
    for order in requests:
        require(order.age == 0, "Later request in activation input")
        row["aborted_count"] += int(order.aborted)
        row["affiliate_count"] += int(order.affiliate)
        if order.op == "buy":
            row["buy_requests"] += 1
            row["buy_requested_nt"] += order.principal
            if not order.filled:
                row["failed_buy_count"] += 1
                row["failed_buy_nt"] += order.principal
        elif order.op == "sell":
            row["sell_requests"] += 1
            row["failed_sell_count"] += int(not order.filled)
        elif order.op == "init":
            row["seed_nt"] += launch["initial_buy_nanoton"]
        elif order.op == "creator_claim":
            row["creator_claim"] += 1
        else:
            row["other_count"] += 1

    external = {"buy": set(), "sell": set()}
    fills = (order for order in requests if order.filled)
    for event, order in zip(events, fills, strict=True):
        side = event["side"]
        require(
            event["event_utc"] == start
            and side == ("buy" if order.op == "init" else order.op)
            and order.output
            == event["jetton_raw" if side == "buy" else "quote_nanoton"],
            "Mismatched activation order",
        )
        amount = event["quote_nanoton"]
        actor = event["trader"].upper()
        row[f"{side}_count"] += 1
        row[f"{side}_nt"] += amount
        if actor == issuer:
            row[f"issuer_{side}_nt"] += amount
        else:
            row[f"external_{side}_nt"] += amount
            row[f"external_{side}_count"] += 1
            if side == "buy" and actor in external[side]:
                row["repeat_external_buys"] += 1
            external[side].add(actor)
        if side == "buy":
            row["max_buy_nt"] = max(row["max_buy_nt"], amount)
    row["new_external_buyers"] = len(external["buy"])
    row["new_external_sellers"] = len(external["sell"])
    final = events[-1] if events else {}
    raised = final.get("raised_funds_nanoton", 0)
    supply = final.get("circulating_supply_raw", 0)
    row["raised_nt"] = raised
    row["price_ratio"] = (
        p["alpha"] * (p["beta"] + raised) / (p["beta"] * (p["alpha"] - supply))
    )
    row["graduated"] = int(final.get("graduated", False))
    result = np.array([row[field] for field in CHANNELS], dtype=np.float64)
    require(np.isfinite(result).all() and (result >= 0).all(), "Invalid activity")
    return result
