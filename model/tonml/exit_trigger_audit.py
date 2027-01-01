"""Independent, exhaustive small-history oracle for the 120/125/245 exit rule.

No release engine, state merging, reserve-box propagation, frozen fixed-clock bounds,
or transactor is used. Work in virtual reserves, including an independent LT walk.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .core import TON, require

MAX_AFTER_ENTRY = 8
DEBIT = TON + 6_967_256
THRESHOLD = TON // 5


def divide(num, den):
    return -(-num // den)


def move(p, uv, buy, amount, extra=0):
    """Integer constant-product trade by rounding *remaining* reserves upward."""
    u, v = uv
    fee = 10000 + p["base_fee_bps"] + extra
    if buy:
        w = v + (amount * 10000 // fee)
        z = divide(u * v, w)
        out = u - z
    else:
        z = u + amount
        w = divide(u * v, z)
        out = (v - w) * 10000 // fee
    if (
        out <= 0
        or not p["alpha"] - p["on_sell_supply"] < z <= p["alpha"]
        or not p["beta"] <= w < p["beta"] + p["raising_funds"]
    ):
        return None
    return out, (z, w)


@dataclass
class Tree:
    cash: list[int] = field(default_factory=list)
    actions: set[int] = field(default_factory=set)
    counts: Counter = field(default_factory=Counter)


def walk(path, claims=()):
    """Enumerate every supported request cancellation and terminal rank without merging."""
    p = path.p
    calls = path.calls
    left = sum(o.age < 65 for o in calls)
    require(
        path.eligible and not path.tail and len(calls) - left <= MAX_AFTER_ENTRY,
        "Unsupported oracle input",
    )
    right = sum(o.age <= 65 for o in calls)
    pos = (p["alpha"], p["beta"])
    book = [pos]
    for o in calls[:right]:
        original = move(p, pos, o.buy, o.amount, o.partner)
        require(original is not None, "Bad input price")
        out, after = original
        require((out if out >= o.minimum else None) == o.observed, "Bad observed receipt")
        if o.observed is not None:
            pos = after
        book.append(pos)
    x, y = book[sum(o.age < 60 for o in calls)]
    limit = divide(TON * x * 20, 21 * y)
    require(limit == path.limit, "Different +60 price ceiling")
    receipt = min((c["lt"] for c in claims if c["age"] > 65), default=None)
    tied = any(c["age"] == 125 for c in claims)
    tree = Tree()
    ct = tree.counts

    def branch(i, uv, held, optional, smaller, expiry):
        ct["nodes"] += 1
        o = calls[i] if i < len(calls) else None
        if expiry is None and (o is None or o.age >= 120):
            candidate = move(p, uv, False, held)
            if candidate is None:
                ct["unverified"] += 1
                return
            expiry = 125 if candidate[0] - DEBIT >= THRESHOLD else 245
            tree.actions.add(expiry)
            ct["trigger_quotes"] += 1
            if expiry == 125 and tied:
                ct["unverified"] += 1
                return
        if o is None or (expiry is not None and o.age >= expiry):
            sale = move(p, uv, False, held)
            if sale is None:
                ct["unverified"] += 1
            else:
                tree.cash.append(sale[0] - DEBIT)
                ct["terminal_values"] += 1
            if o is None or o.age > expiry:
                return
            ct["additional_sale_ranks"] += 1
        if receipt is not None and o.lt > receipt:
            optional = True
        if not optional and not o.buy and smaller:
            if not o.actor:
                ct["unverified"] += 1
                return
            if o.actor in smaller:
                optional = True
        if not o.buy and o.amount > p["alpha"] - uv[0] - held:
            if optional:
                branch(i + 1, uv, held, True, smaller, expiry)
            else:
                ct["unverified"] += 1
            return
        current = move(p, uv, o.buy, o.amount, o.partner)
        if current is None:
            ct["unverified"] += 1
            if optional:
                branch(i + 1, uv, held, True, smaller, expiry)
            return
        out, after = current
        executable = out >= o.minimum
        optional = optional or executable != (o.observed is not None)
        if optional or not executable:
            branch(i + 1, uv, held, optional, smaller, expiry)
        if executable:
            if optional:
                ct["optional_branches"] += 1
            if not optional and o.buy and out < o.observed:
                smaller = smaller | {o.actor}
            branch(i + 1, after, held, optional, smaller, expiry)

    for i in range(left, right + 1):
        ct["entry_ranks"] += 1
        entry = move(p, book[i], True, TON)
        if entry is None:
            ct["unverified"] += 1
        elif entry[0] < limit:
            ct["refusals"] += 1
            tree.cash.append(0)
        else:
            branch(i, entry[1], entry[0], False, frozenset(), None)
    return tree


def compare(path, claims, q, sums):
    if not path.eligible or path.tail or sum(o.age >= 65 for o in path.calls) > MAX_AFTER_ENTRY:
        return
    tree = walk(path, claims)
    c = tree.counts
    sums.update(c)
    sums["checked"] += 1
    sums["settlement_inputs"] += int(bool(claims))
    require(
        (c["entry_ranks"], c["refusals"]) == (q.entries, q.misses), "Different independent admission"
    )
    if c["unverified"]:
        require(q.status == "unknown", "Unsupported independent branch was priced")
        sums["unverified_rows"] += 1
        return
    side = (
        "miss"
        if not tree.actions
        else "both"
        if len(tree.actions) == 2
        else "early"
        if 125 in tree.actions
        else "wait"
    )
    require(q.trigger == side, "Independent trigger decision differs")
    sums["choice_" + side] += 1
    require(
        tree.cash and q.low is not None and q.low <= min(tree.cash) <= max(tree.cash) <= q.high,
        "An independently reachable amount is missing",
    )
    sums["closed"] += 1
    exact = (q.low, q.high) == (min(tree.cash), max(tree.cash))
    sums["matching_extrema"] += int(exact)
    require(exact or q.status == "bounded", "A supposedly strict result differs")
