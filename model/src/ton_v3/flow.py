"""Features of the first fifteen seconds. No clock, outcome data or I/O here."""

from __future__ import annotations

import math
from collections import Counter

from ton_v2 import market as m
from ton_v2 import orders, structure
from tonml.core import TON, require

SIZE = m.SIZES[0]
BASE = 168
DECAY = (1, 4, 12)
AGGREGATES = (
    "net",
    "buy",
    "sell",
    "organic_net",
    "new_buy",
    "issuer_net",
    "net_count",
    "external_count",
    "pressure",
    "excess",
    "upticks",
)
FLOW = (
    "reserve",
    "beta",
    "fee",
    "fraction_raised",
    "distance_to_target",
    "primary_share",
    "unique_buyers",
    "external_wallets",
    "holder_hhi",
    "buy_hhi",
    "top2_share",
    "top3_share",
    "new_wallet_share",
    "new_amount_share",
    "outside_fills",
    "issuer_exit",
    "turnover",
    "toxic_exit",
    "reversals",
    "peak_drawdown",
    "close_from_open",
    "squared_moves",
    "absolute_moves",
    "first_gap",
    "last_gap",
    "same_second",
    "amount_entropy",
    "exit_share",
    "liquidity_added",
    "largest_entry",
    "last_buy",
    "last_sale",
    "positive_seconds",
    "negative_seconds",
    "max_batch",
    "active_seconds",
    "ext_over_issuer",
    "holders_per_ton",
    "round_trips",
    "rare_ticket_share",
    *(f"seconds_{h}_{k}" for h in DECAY for k in AGGREGATES),
    *(f"events_{h}_{k}" for h in (1, 3, 6) for k in AGGREGATES),
)


def signed_flow(px, state):
    """Signed quote flow relative to virtual reserves, not limit-book OFI.

    All weights are relative to the observation boundary. Logical transaction
    order is already validated by positions(). An initiator is not a new buyer.
    """
    launch = px["launch"]
    start = launch["activation_utc"]
    issuer = launch["request_sender"].upper()
    origin = launch["parameters"]
    beta = origin["beta"]
    x, reserve, fee, _, _, supply = state
    goal = max(1, origin["raising_funds"])
    buyers, holdings, tickets, seconds = Counter(), Counter(), Counter(), Counter()
    peak = previous = beta
    events = px["events"]
    buys = sells = outside = first_outside = inside = sold = biggest = 0
    first, last, last_buy, last_sell = 15, -1, -1, -1
    external_fills = changes = 0
    order_moves = []
    levels, net, ticks = [], [], []
    for row in events:
        age = row["event_utc"] - start
        who = row["trader"].upper()
        buy = row["side"] == "buy"
        sign = 1 if buy else -1
        amount = row["quote_nanoton"]
        require(
            0 <= age < m.CLOSE and age >= last and amount >= 0, "Invalid flow clock"
        )
        quote = sign * amount
        current = beta + row["raised_funds_nanoton"]
        require(current > 0 and previous > 0, "Nonpositive depth")
        external = who != issuer
        new = buy and external and who not in buyers
        holdings[who] += sign * row["jetton_raw"]
        if buy:
            buys += amount
            buyers[who] += amount
            tickets[amount] += 1
            last_buy = age
            if external:
                first = min(first, age)
                outside += amount
                first_outside += int(new) * amount
                biggest = max(biggest, amount)
                external_fills += 1
            else:
                inside += amount
        else:
            sells += amount
            last_sell = age
            if not external:
                sold += amount
        pressure = quote / previous
        move = math.log(current / previous)
        if ticks and ticks[-1] != sign:
            changes += 1
        ticks.append(sign)
        net.append(pressure)
        seconds[age] += move
        order_moves.append(move)
        levels.append(
            (
                age,
                (
                    pressure,
                    max(0.0, pressure),
                    max(0.0, -pressure),
                    pressure * external,
                    pressure * new,
                    pressure * (not external),
                    sign,
                    sign * external,
                    move,
                    pressure - move,
                    int(move > 0),
                ),
            )
        )
        peak = max(peak, current)
        previous, last = current, age
    require(previous == reserve and x > 0, "Inconsistent flow state")
    shares = sorted(
        (max(0, v) / max(supply, 1) for v in holdings.values()), reverse=True
    )
    ticket_n = max(1, tickets.total())
    wallets = len(buyers) - int(issuer in buyers)
    entries = [v / ticket_n for v in tickets.values()]
    values = [
        reserve / TON,
        beta / TON,
        fee / 10000,
        (reserve - beta) / goal,
        (goal + beta - reserve) / reserve,
        inside / max(1, buys),
        len(buyers),
        wallets,
        math.fsum(u * u for u in shares),
        math.fsum((v / max(1, buys)) ** 2 for v in buyers.values()),
        sum(shares[:2]),
        sum(shares[:3]),
        wallets / max(1, external_fills),
        first_outside / max(1, outside),
        external_fills,
        sold / max(1, inside),
        (buys + sells) / beta,
        sells / max(1, buys),
        changes / max(1, len(ticks) - 1),
        math.log(reserve / peak),
        math.log(reserve / beta),
        math.fsum(v * v for v in order_moves),
        math.fsum(map(abs, order_moves)),
        first,
        m.CLOSE - last,
        (len(ticks) - len(seconds)) / max(1, len(ticks)),
        -math.fsum(u * math.log(u) for u in entries),
        sum(v <= 0 for k, v in holdings.items() if k in buyers) / max(1, len(buyers)),
        math.fsum(net),
        biggest / reserve,
        m.CLOSE - last_buy,
        m.CLOSE - last_sell,
        sum(v > 0 for v in seconds.values()),
        sum(v < 0 for v in seconds.values()),
        max(seconds.values(), default=0),
        len(seconds),
        outside / (inside + TON),
        wallets / (1 + outside / TON),
        sum(v <= 0 for k, v in holdings.items() if k != issuer and k in buyers),
        sum(v == 1 for v in tickets.values()) / ticket_n,
    ]
    for h in DECAY:
        weights = [(2 ** ((age - m.CLOSE) / h), item) for age, item in levels]
        for j in range(len(AGGREGATES)):
            values.append(math.fsum(weight * item[j] for weight, item in weights))
    for n in (1, 3, 6):
        for j in range(len(AGGREGATES)):
            values.append(math.fsum(item[j] for _, item in levels[-n:]))
    require(len(values) == len(FLOW) and all(map(math.isfinite, values)), "Flow shape")
    return tuple(values)


def vector(parts, px, marks, mode):
    """Use one row per launch and a fixed reference stake for the old input map."""
    state, _ = parts
    features = structure.raw_vector(parts, SIZE)[3]
    require(len(features) == BASE, "V2 feature shape")
    if mode == "base":
        return features
    flow = signed_flow(px, state)
    if mode == "flow":
        return (*features, *flow)
    require(mode == "intent" and marks is not None, "Missing request stream")
    book = orders.features(orders.context(px, marks), SIZE)
    return (*features, *flow, *book)
