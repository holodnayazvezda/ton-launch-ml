"""Price limits and failed orders. Same reduction for the older census and live verified views."""

from __future__ import annotations

import math
from collections import Counter
from itertools import pairwise
from typing import NamedTuple

from model.engine.common.artifacts import TON, require
from model.engine.pricing import execution

NAMES = (
    "zero_query",
    "issuer_minimal",
    "issuer_guard",
    "issuer_pays_affiliate",
    "number_buys",
    "number_sells",
    "different_buyers",
    "rejected_buyers",
    "failed_without_retry",
    "failed_no_event",
    "late_failures",
    "failed_demand_fraction",
    "retry_success",
    "rejected_sells",
    "affiliate_share",
    "minimum_unset",
    "strict_minimum",
    "minimum_fraction",
    "min_10bp",
    "min_gap_sd",
    "slippage05",
    "slippage10",
    "min_declined",
    "late_demand",
    "repeat_amount",
    "integer_amount",
    "external_share",
    "creator_trades",
    "aborted",
    "init_to_buy",
    "latest_request",
    "last_two_seconds",
    "fail_timing",
    "sold_guard",
    "sold_loose",
    "n_requests_latest",
    "guarded_exits",
    "successive_misses",
    "other",
    "late_slippage",
    "slippage_downside",
    "bid_energy",
    "sell_request",
    "no_buys",
)
PHYSICAL = (
    "reserve_impact",
    "required_growth_flow",
    "required_decline_flow",
    "near_entry_limit",
    "shortage",
    "loss_margin",
    "self_liquidation",
    "flow_above_limit",
    "exposure_ratio",
    "shortage_scaled",
    "base_loss",
)


class Order(NamedTuple):
    age: int
    op: str
    filled: bool
    aborted: bool
    principal: int | None
    minimum: int | None
    output: int | None
    affiliate: bool
    creator: bool
    actor: int | None


def from_marks(marks):
    orders = []
    for r in marks:
        require(
            len(r) == 16 and (r[1] not in ("init", "buy", "sell") or r[4]),
            "Unknown request",
        )
        orders.append(
            Order(r[0], r[1], r[2], r[3], r[5], r[6], r[7], bool(r[8]), r[10], r[11])
        )
    return orders, bool(marks[0][9])


def from_view(view):
    px = view["prefix"]
    start = px["launch"]["activation_utc"]
    issuer = px["launch"]["request_sender"].upper()
    events = {r["transaction_hash"].lower(): r for r in px["events"]}
    require(len(events) == len(px["events"]), "Repeated event")
    actors = {}
    orders = []
    for r in view["records"]:
        name = r["operation"]
        age = r["utime"] - start
        require(
            age == r["age_seconds"]
            and 0 <= age < execution.CLOSE
            and (name not in ("init", "buy", "sell") or r["terms"] == "decoded"),
            "Bad raw order",
        )
        event = events.pop(r["hash"].lower(), None)
        owner = (r.get("request_owner") or r.get("sender") or "").upper()
        qty = None
        if event is not None:
            require(
                event["event_utc"] == r["utime"]
                and r["lt"] == event["transaction_lt"]
                and event["side"] == ("buy" if name == "init" else name),
                "Event order",
            )
            qty = event["jetton_raw" if event["side"] == "buy" else "quote_nanoton"]
        actor = (
            actors.setdefault(owner, len(actors))
            if owner and name in ("buy", "sell")
            else None
        )
        orders.append(
            Order(
                age,
                name,
                event is not None,
                r["aborted"],
                r.get("requested_amount"),
                r.get("min_out"),
                qty,
                r.get("referrer_id") is not None or r.get("partner_id") is not None,
                owner == issuer,
                actor,
            )
        )
    require(not events, "Missing requests")
    return orders, bool(view["flags"][0])


def fill_ratio(r):
    if not r.filled:
        return 0.0
    require(
        type(r.minimum) is type(r.output) is int
        and 0 <= r.minimum <= r.output
        and r.output > 0,
        "Inconsistent execution",
    )
    return r.minimum / r.output


def common(rows, zero):
    require(
        rows
        and rows[0].op == "init"
        and rows[0].age == 0
        and all(0 <= r.age < 15 for r in rows)
        and all(r.age <= s.age for r, s in pairwise(rows)),
        "Clock",
    )
    start = rows[0]
    buys = [r for r in rows[1:] if r.op == "buy"]
    sells = [r for r in rows[1:] if r.op == "sell"]
    require(
        all(
            r.actor is not None
            and type(r.principal) is int
            and r.principal >= 0
            and type(r.minimum) is int
            and r.minimum >= 0
            for r in buys + sells
        ),
        "Request without terms",
    )
    filled = [r for r in buys if r.filled]
    exits = [r for r in sells if r.filled]
    fails = [r for r in buys if not r.filled]
    rejected = [r for r in sells if not r.filled]
    actors = {r.actor for r in buys}
    denied = {r.actor for r in fails}
    success = {r.actor for r in filled}
    seen = set()
    retries = set()
    streak = top = 0
    for r in buys:
        if not r.filled:
            seen.add(r.actor)
            streak += 1
            top = max(streak, top)
        else:
            if r.actor in seen:
                retries.add(r.actor)
            streak = 0
    total = sum(r.principal for r in buys)
    lost = sum(r.principal for r in fails)
    paid = sum(r.principal for r in filled)
    last = max((r.age for r in buys), default=-1)
    ratios = [fill_ratio(r) for r in filled]
    sales = [fill_ratio(r) for r in exits]
    mean = math.fsum(ratios) / max(1, len(ratios))
    variance = math.fsum((x - mean) ** 2 for x in ratios) / max(1, len(ratios))
    ticks = Counter(r.principal for r in buys)
    count = len(buys)
    div = max(1, count)
    mfill = max(1, len(filled))
    ns = max(1, len(sells))
    values = (
        zero,
        (start.minimum or 0) <= 1,
        fill_ratio(start),
        start.affiliate,
        count / (count + 4),
        len(sells) / (len(sells) + 3),
        len(actors) / (len(actors) + 3),
        len(denied) / (len(actors) + 1),
        len(denied - success) / (len(denied) + 1),
        len(fails) / div,
        sum(r.age >= 10 for r in fails) / max(1, len(fails)),
        lost / max(1, total),
        len(retries) / (len(denied) + 1),
        len(rejected) / ns,
        sum(r.affiliate for r in buys) / div,
        sum(r.minimum <= 1 for r in buys) / div,
        sum(x >= 0.95 for x in ratios) / mfill,
        mean,
        sum(x >= 0.999 for x in ratios) / mfill,
        math.sqrt(variance),
        sum(0.93 <= x < 0.98 for x in ratios) / mfill,
        sum(0.88 <= x < 0.93 for x in ratios) / mfill,
        sum(r.minimum > 1 for r in fails) / max(1, len(fails)),
        sum(r.principal for r in buys if r.age >= 10) / max(1, total),
        max(ticks.values(), default=0) / div,
        sum(r.principal % TON == 0 for r in buys) / div,
        sum(r.principal for r in buys if not r.creator) / max(1, total),
        sum(r.creator for r in buys + sells) / (1 + count + len(sells)),
        sum(r.aborted for r in rows) / len(rows),
        (15 - buys[0].age) / 15 if buys else 0.0,
        (last + 1) / 15,
        sum(r.age >= 13 for r in buys) / div,
        sum(r.age for r in fails) / max(1, len(fails) * 15),
        math.fsum(sales) / ns,
        sum(r.minimum <= 1 for r in sells) / ns,
        sum(r.age == last for r in buys) / div,
        sum(x > 0.95 for x in sales) / ns,
        top / (top + 2),
        sum(r.op not in ("buy", "sell", "init") for r in rows) / len(rows),
        math.fsum(fill_ratio(r) for r in filled if r.age >= 10) / mfill,
        math.fsum((1.0 - x) * r.principal for x, r in zip(ratios, filled, strict=True))
        / max(1, paid),
        math.tanh(total / (30 * TON)),
        bool(sells),
        not buys,
    )
    require(
        len(values) == len(NAMES) and all(0 <= v <= 1.000001 for v in values),
        "Order shape",
    )
    return tuple(float(v) for v in values)


def context(px, orders):
    common_terms = common(*orders)
    state = execution.stress.positions(px)
    spent = sum(r["quote_nanoton"] for r in px["events"] if r["side"] == "buy")
    return state, spent, common_terms


def features(parts, amount):
    """Constant-product approximations for features only, not price or payoff labels."""
    state, spent, summary = parts
    x, y, fee, creator, largest, supply = state
    friction = (1 + fee / 10000.0) ** 2
    base = execution.stress.shock(x, y, fee, amount)
    growth = math.sqrt((1.20 + execution.stress.COST / amount) * friction) - 1.0
    down = max(0.0, 1 - math.sqrt((0.80 + execution.stress.COST / amount) * friction))
    buy = amount / (1 + fee / 10000)
    limit = max(
        0.0, (math.sqrt(buy * buy + 4 * y * y * 1.05 / (1 + fee / 10000)) - buy) / 2 - y
    )
    weakness = base(creator) - 0.20
    needed = growth * y
    extra = (
        math.tanh(amount * 50 / y),
        math.tanh(needed / (100 * TON)),
        math.tanh(y * down / (100 * TON)),
        math.tanh(limit / (10 * TON)),
        math.tanh((needed - spent) / (10 * TON)),
        math.tanh(50 * weakness),
        math.tanh(5 * base(largest)),
        math.tanh(spent / (limit + TON)),
        math.tanh((supply / max(1, x)) * 10),
        math.tanh((needed - spent) / (max(1, needed))),
        math.tanh(20 * base(0)),
    )
    require(
        len(extra) == len(PHYSICAL) and all(map(math.isfinite, extra)), "Price terms"
    )
    return summary + extra
