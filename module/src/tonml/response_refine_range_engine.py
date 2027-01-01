"""Finite union of conservative integer reserve enclosures. No loss of paths by pruning."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import NamedTuple

from . import response_bounds as rb
from . import response_refine_engine as exact
from .core import TON, require

BOXES = 64
RANK = 65536
LAUNCH = 262144
D = 10000


class Box(NamedTuple):
    ul: int
    uh: int
    vl: int
    vh: int
    kl: int
    kh: int


@dataclass
class Work:
    used: int = 0
    peak: int = 0
    compressed: int = 0
    stages: int = 0


def ceil(n, d):
    return (n + d - 1) // d


def constrain(ul, uh, vl, vh, kl, kh):
    """Contract only by necessary conditions on a positive integer reserve product."""
    if ul > uh or vl > vh:
        return None
    require(ul > 0 and vl > 0 and kl > 0, "Invalid virtual reserve")
    kl = max(kl, ul * vl)
    kh = min(kh, uh * vh)
    if kl > kh:
        return None
    ul = max(ul, ceil(kl, vh))
    uh = min(uh, kh // vl)
    if ul > uh:
        return None
    vl = max(vl, ceil(kl, uh))
    vh = min(vh, kh // ul)
    return Box(ul, uh, vl, vh, kl, kh) if vl <= vh else None


def root(b, k):
    """Largest nonnegative x with x(x+b) <= k, rounded only using integer arithmetic."""
    return (isqrt(b * b + 4 * k) - b) // 2


def join(group):
    """One enclosing box contains every original state. Never average or drop a box."""
    require(group, "Empty merge")
    if len(group) == 1:
        return group[0]
    return Box(
        min(q.ul for q in group),
        max(q.uh for q in group),
        min(q.vl for q in group),
        max(q.vh for q in group),
        min(q.kl for q in group),
        max(q.kh for q in group),
    )


def compress(options, limit=BOXES):
    require(type(limit) is int and limit > 0, "Invalid number of enclosures")
    unique = list(dict.fromkeys(options))
    n = len(unique)
    require(n > 0, "Lost cancellation path")
    if n <= limit:
        return unique
    unique.sort(key=lambda q: (q.vl + q.vh, q.vl, q.uh, q.ul, q.kl, q.kh))
    return [join(unique[i * n // limit : (i + 1) * n // limit]) for i in range(limit)]


def purchase(p, q, order):
    fee = D + p["base_fee_bps"] + order.partner
    cash = order.amount * D // fee
    # Before applying the minimum, consider even unsupported or graduating orders.
    if not cash or q.ul * cash // (q.vh + cash) <= 0:
        raise exact.Missing("possible_buy_rounding")
    lowest = max(ceil(q.ul * q.vl, q.vl + cash), ceil(q.kl, q.vh + cash))
    if lowest <= p["alpha"] - p["on_sell_supply"] or q.vh + cash >= p["beta"] + p["raising_funds"]:
        raise exact.Missing("possible_graduation")
    threshold = max(1, order.minimum)
    # A fill implies u*c >= threshold*(v+c), hence v(v+c) <= K_max*c/threshold.
    allowed = constrain(
        max(q.ul, ceil(threshold * (q.vl + cash), cash)),
        q.uh,
        q.vl,
        min(q.vh, q.uh * cash // threshold - cash, root(cash, q.kh * cash // threshold)),
        q.kl,
        q.kh,
    )
    if allowed is None:
        return None
    ul, uh, vl, vh, kl, kh = allowed
    # u' = ceil(u*v/(v+c)) is increasing in both u and v.
    return constrain(
        ceil(ul * vl, vl + cash),
        min(ceil(uh * vh, vh + cash), uh - threshold),
        vl + cash,
        vh + cash,
        kl,
        kh + vh + cash - 1,
    )


def sale(p, held, q, order):
    amount = order.amount
    # Even freely transferred circulating units cannot include our holdings.
    q = constrain(q.ul, min(q.uh, p["alpha"] - held - amount), q.vl, q.vh, q.kl, q.kh)
    if q is None:
        return None
    fee = D + p["base_fee_bps"] + order.partner
    if (q.vl * amount // (q.uh + amount)) * D // fee <= 0:
        raise exact.Missing("possible_sell_rounding")
    threshold = ceil(max(1, order.minimum) * fee, D)
    # A fill needs gross >= ceil(minNet*fee/D), including both integer divisions.
    allowed = constrain(
        q.ul,
        min(q.uh, q.vh * amount // threshold - amount, root(amount, q.kh * amount // threshold)),
        max(q.vl, ceil(threshold * (q.ul + amount), amount)),
        q.vh,
        q.kl,
        q.kh,
    )
    if allowed is None:
        return None
    ul, uh, vl, vh, kl, kh = allowed
    return constrain(
        ul + amount,
        uh + amount,
        ceil(vl * ul, ul + amount),
        min(ceil(vh * uh, uh + amount), vh - threshold),
        kl,
        kh + uh + amount - 1,
    )


def propagation(p, held, initial, events, work, *, limit=BOXES):
    u, v = p["alpha"] - initial.supply, p["beta"] + initial.raised
    require(
        0 < held <= initial.supply < p["on_sell_supply"]
        and 0 <= initial.raised < p["raising_funds"]
        and u * v >= p["alpha"] * p["beta"],
        "Bad initial state",
    )
    boxes = [Box(u, u, v, v, u * v, u * v)]
    local = 0
    for order in events:
        n = len(boxes)
        if local + n > RANK:
            raise exact.Missing("rank_limit")
        if work.used + n > LAUNCH:
            raise exact.Missing("launch_limit")
        local += n
        work.used += n
        next_boxes = list(boxes)
        for q in boxes:
            result = purchase(p, q, order) if order.buy else sale(p, held, q, order)
            if result is not None:
                require(
                    result.ul > p["alpha"] - p["on_sell_supply"]
                    and result.uh <= p["alpha"] - held
                    and result.vl >= p["beta"]
                    and result.vh < p["beta"] + p["raising_funds"],
                    "Computed state left the supported domain",
                )
                next_boxes.append(result)
        boxes = compress(next_boxes, limit)
        work.stages += 1
        work.peak = max(work.peak, len(boxes))
        work.compressed += int(len(next_boxes) > limit)
    denominator = D + p["base_fee_bps"]
    low = min((q.vl * held // (q.uh + held)) * D // denominator for q in boxes)
    high = max((q.vh * held // (q.ul + held)) * D // denominator for q in boxes)
    if low <= 0:
        raise exact.Missing("possible_exit_rounding")
    require(low <= high, "Reversed terminal envelope")
    return low - TON - rb.COST, high - TON - rb.COST


def refine(path, i, j, outcome, work):
    start = outcome.conflict
    require(
        outcome.reason in ("minimum_changed", "seller_dependency")
        and start is not None
        and i <= start < j <= len(path.calls),
        "No verified cancellation point",
    )
    held, initial, _ = exact.fixed(path, i, j, start, inventory=False)
    try:
        low, high = propagation(path.p, held, initial, path.calls[start:j], work)
        return exact.Evidence(low, high, "complete")
    except exact.Missing as err:
        return exact.Evidence(None, None, str(err))
