"""Model v2. Pure-Python first-minute features and inference. No future states or provider queries."""

from __future__ import annotations

import math
from collections import defaultdict

from .core import OBSERVE, TON, require
from .features import DYNAMIC, FLOW, native_prefix
from .inference import (
    ROOT_FIELDS,
    SCHEMA,
    _address,
    _amount,
    _exact,
    _validate_contract,
    _verified_events,
)
from .mark_plan import ALERT, COST, STAKE
from .score import predict_head

FACTORY = "0:2691DE0F77FC60516E1BF4C2EBCA07F448E7D1D845156BF882B555869D807684"
STATE = (
    "base_fee_bps",
    "initial_ton",
    "raised_ton",
    "fraction_raised",
    "fraction_sold",
    "curve_cap_ton",
    "reserve_ton",
    "requester_sales_ton",
    "other_inflow_ton",
)
ECONOMIC = (
    "no_entry",
    "immediate_loss",
    "required_credit_ton",
    "possible_on_curve",
    "pressure",
    "late_pressure",
    "outsider_pressure",
    "requester_share",
    "first_block_fraction",
    "top_exit_risk",
    "creator_exit_risk",
    "distinct_owners_left",
    "largest_position",
    "late_fresh_spend_ton",
    "late_return_spend_ton",
    "sell_through_first_group",
    "matched_in_minute",
    "first_trade_delay",
    "largest_late_fraction",
    "reserve_momentum",
    "post_initial_return",
    "last_15_return",
    "last_30_return",
    "log_price_range",
    "realized_volatility",
    "off_peak",
    "elapsed_since_peak",
    "last_10_buy",
    "last_10_sell",
    "churn",
    "roundtrip_traders",
    "requester_gone",
    "negative_inventory",
    "margin_to_graduation",
    "large_others",
    "buyer_retention",
    "new_holders",
    "median_size_ton",
)
COMPACT = (
    FLOW
    + STATE
    + (
        "pressure",
        "late_pressure",
        "outsider_pressure",
        "top_exit_risk",
        "immediate_loss",
        "possible_on_curve",
        "last_15_return",
        "off_peak",
        "churn",
        "buyer_retention",
    )
)
FULL = DYNAMIC + STATE + ECONOMIC


def breakeven(p, supply, raised, *, stake=STAKE, cost=COST):
    """Minimum further curve credit from a single hypothetical other buy.

    Hold the caller's entry fixed. Compute the quote after one other buy on the
    unperturbed curve and add back our credit and tokens for the sale. Stops
    before the reserved graduation region. This is a scale feature, not a forecast.
    """
    x, y = p["alpha"] - supply, p["beta"] + raised
    fee = 10000 + p["base_fee_bps"]
    credit = stake * 10000 // fee
    units = x * credit // (y + credit)
    room = p["raising_funds"] - raised - credit - 1
    slots = p["on_sell_supply"] - supply - units - 1
    if room < 0 or slots < 0 or units <= 0:
        return None, None
    gross = (y + credit) * units // x
    immediate = gross * 10000 // fee - stake - cost
    # floor(x*f/(y+f)) <= slots is equivalent to (x-slots-1)*f < (slots+1)*y.
    upper = min(room, ((slots + 1) * y - 1) // (x - slots - 1))

    def profitable(extra):
        other = x * extra // (y + extra)
        value = (y + credit + extra) * units // (x - other)
        return value * 10000 // fee > stake + cost

    if not profitable(upper):
        return immediate, None
    low = -1
    while low + 1 < upper:
        mid = (low + upper) // 2
        if profitable(mid):
            upper = mid
        else:
            low = mid
    return immediate, upper


def market_features(launch, events):
    x = native_prefix(launch, events)
    require(
        all(e["age_seconds"] < OBSERVE for e in events)
        and all(
            a["transaction_lt"] < b["transaction_lt"] and a["age_seconds"] <= b["age_seconds"]
            for a, b in zip(events, events[1:])
        ),
        "Invalid event order",
    )
    p = launch["parameters"]
    requester = launch["request_sender"]
    inventory = defaultdict(int)
    purchases = defaultdict(int)
    late = defaultdict(int)
    cashflow = [0, 0, 0]
    prior = set()
    early_owners = set()
    late_new = late_repeat = early_sold = buy10 = sell10 = 0
    first = noncreator = negative = 0
    matched = set()
    supply = raised = 0
    base = p["beta"] / p["alpha"]
    prices = [0.0]
    max_time = 0
    peak = 0.0
    r15 = r30 = initial_move = 0.0
    buys = []
    last_raised = 0
    for e in events:
        q, u, t = e["quote_nanoton"], e["jetton_raw"], e["age_seconds"]
        trader = e["trader"].upper()
        buy = e["side"] == "buy"
        signed = u if buy else -u
        inventory[trader] += signed
        negative += int(inventory[trader] < 0)
        supply = e["circulating_supply_raw"]
        raised = e["raised_funds_nanoton"]
        delta = raised - last_raised
        last_raised = raised
        own = trader == requester
        if t == 0 and buy:
            first += q
        if not own:
            noncreator += delta
        cashflow[0] += delta
        if t >= 30:
            cashflow[1] += delta
        if t >= 45:
            cashflow[2] += delta
        if buy:
            buys.append(q)
            purchases[trader] += q
            if t < 30:
                early_owners.add(trader)
            else:
                late[trader] += q
                if trader in prior:
                    late_repeat += q
                else:
                    late_new += q
            prior.add(trader)
            if t >= 50:
                buy10 += q
        else:
            if trader in early_owners:
                early_sold += q
            if trader in prior:
                matched.add(trader)
            if t >= 50:
                sell10 += q
        value = math.log(((p["beta"] + raised) / (p["alpha"] - supply)) / base)
        prices.append(value)
        if value > peak:
            peak, max_time = value, t
        if t < 30:
            r30 = value
        if t < 45:
            r15 = value
        if e["origin"] == "factory_initial_buy":
            initial_move = value
    net, pressure = breakeven(p, supply, raised)
    scale = pressure if pressure is not None else max(TON, p["raising_funds"] - raised)

    def relative(q):
        return min(100.0, max(-100.0, q / max(1, scale)))

    total = sum(buys)
    # Inter-wallet transfers do not emit curve trades. Flow balances are proxies,
    # never verified ownership. No individual can hold more than total supply.
    maximum = min(supply, max(inventory.values(), default=0))
    holders = [a for a in inventory if inventory[a] > 0]

    def removed(q):
        q = min(supply, q)
        return (p["beta"] + raised) * q // (p["alpha"] - supply + q) if q > 0 else 0

    buy_sorted = sorted(buys)
    n = len(buys)
    median = (buy_sorted[n // 2] + buy_sorted[(n - 1) // 2]) / (2 * TON) if n else 0.0
    extras = dict(
        no_entry=int(net is None or x["graduated_60s"]),
        immediate_loss=-net / STAKE if net is not None else 0.0,
        required_credit_ton=pressure / TON if pressure is not None else 0.0,
        possible_on_curve=int(pressure is not None),
        pressure=relative(cashflow[0]),
        late_pressure=relative(cashflow[1]),
        outsider_pressure=relative(noncreator),
        requester_share=purchases[requester] / max(1, total),
        first_block_fraction=first / max(1, total),
        top_exit_risk=relative(removed(maximum)),
        creator_exit_risk=relative(removed(inventory[requester])),
        distinct_owners_left=len(holders),
        largest_position=maximum / max(1, supply),
        late_fresh_spend_ton=late_new / TON,
        late_return_spend_ton=late_repeat / TON,
        sell_through_first_group=early_sold / max(1, total),
        matched_in_minute=len(matched) / max(1, len(prior)),
        first_trade_delay=next(
            (e["age_seconds"] for e in events if e["origin"] == "ordinary_trade"), OBSERVE
        ),
        largest_late_fraction=max(late.values(), default=0) / max(1, sum(late.values())),
        reserve_momentum=prices[-1],
        post_initial_return=prices[-1] - initial_move,
        last_15_return=prices[-1] - r15,
        last_30_return=prices[-1] - r30,
        log_price_range=max(prices) - min(prices),
        realized_volatility=math.sqrt(sum((a - b) ** 2 for a, b in zip(prices, prices[1:]))),
        off_peak=peak - prices[-1],
        elapsed_since_peak=OBSERVE - max_time,
        last_10_buy=buy10 / TON,
        last_10_sell=sell10 / TON,
        churn=(sum(abs(a - b) for a, b in zip(prices, prices[1:])) - abs(prices[-1])),
        roundtrip_traders=sum(inventory[o] == 0 for o in matched),
        requester_gone=int(requester in prior and inventory[requester] <= 0),
        negative_inventory=negative,
        margin_to_graduation=(p["raising_funds"] - raised) / TON,
        large_others=sum(q >= 10 * TON and a != requester for a, q in purchases.items()),
        buyer_retention=len(holders) / max(1, len(prior)),
        new_holders=sum(a not in early_owners for a in holders),
        median_size_ton=median,
    )
    require(tuple(extras) == ECONOMIC, "Market schema mismatch")
    x.update(extras)
    return x


def market_inputs(payload):
    _exact(payload, ROOT_FIELDS)
    require(
        payload["schema"] == SCHEMA
        and payload["network"] == "ton-mainnet"
        and payload["quote"] == "TON"
        and _address(payload["factory"]) == FACTORY,
        "Unexpected TON launchpad",
    )
    launch = _validate_contract(payload["launch"])
    require(
        _amount(payload["through_utc_exclusive"]) == launch["activation_utc"] + OBSERVE,
        "Expected first minute only",
    )
    return market_features(launch, _verified_events(launch, payload["events"]))


def raw_value(estimator, x):
    values = [float(x[key]) for key in estimator["columns"]]
    require(all(math.isfinite(v) for v in values), "Invalid value model input")
    raw = estimator["intercept"]
    for tree in estimator["trees"]:
        i = 0
        while len(tree[i]) > 1:
            f, cut, left, right = tree[i]
            i = left if values[f] <= cut else right
        raw += tree[i][0]
    return float(min(1.0, max(-(STAKE + COST) / STAKE, raw))) * STAKE / TON


def market_scores(bundle, x):
    support = predict_head(bundle["activity"], x)
    p = predict_head(bundle["win"], x)
    p = p * support if bundle["win"]["conditional"] else min(p, support)
    # Loss and a positive mark are mutually exclusive.
    loss = min(1.0 - p, predict_head(bundle["loss"], x))
    value = raw_value(bundle["value"], x)
    can = not bool(x["no_entry"] or x["graduated_60s"])
    watch = can and p >= ALERT
    return dict(
        p_positive_mark=p,
        p_activity=support,
        p_loss20_or_unavailable=loss,
        estimated_capped_net_ton=value,
        watch=bool(watch),
        high=bool(can and p >= bundle["q90"]),
        value_gate=bool(watch and value > 0),
    )
