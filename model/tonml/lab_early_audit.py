"""Independent short-path oracle on unshifted market ages for 30/35/90/95/215."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter

from .core import TON, require
from .exit_trigger_audit import DEBIT, MAX_AFTER_ENTRY, THRESHOLD, Tree, divide, move

DECISION, ENTRY, TRIGGER, EARLY, LATE = (30, 35, 90, 95, 215)


def book_at_entry(params, calls, right):
    states = [(params["alpha"], params["beta"])]
    for order in calls[:right]:
        reserves = states[-1]
        original = move(params, reserves, order.buy, order.amount, order.partner)
        require(
            original is not None,
            "Independent replay cannot price the original pre-entry order",
        )
        out, after = original
        require(
            (out if out >= order.minimum else None) == order.observed,
            "Original pre-entry receipt differs",
        )
        states.append(after if order.observed is not None else reserves)
    return states


def walk(params, calls, ages, claims, limit, book, left, right):
    """Follow all request cancellations and same-second sale ranks without state merging."""
    payment = next((claim["lt"] for claim in claims if claim["age"] > ENTRY), None)
    payment_at_early = any(claim["age"] == EARLY for claim in claims)
    tree = Tree()
    counts = tree.counts

    def branch(i, reserves, held, optional, smaller, expiry):
        counts["nodes"] += 1
        order = calls[i] if i < len(calls) else None
        age = ages[i] if order is not None else LATE + 1
        if expiry is None and age >= TRIGGER:
            quote = move(params, reserves, False, held)
            if quote is None:
                counts["unverified"] += 1
                return
            expiry = EARLY if quote[0] - DEBIT >= THRESHOLD else LATE
            tree.actions.add(expiry)
            counts["trigger_quotes"] += 1
            if expiry == EARLY and payment_at_early:
                counts["unverified"] += 1
                counts["unverified_exit_payment_tie"] += 1
                return

        if expiry is not None and age >= expiry:
            sale = move(params, reserves, False, held)
            if sale is None:
                counts["unverified"] += 1
            else:
                tree.cash.append(sale[0] - DEBIT)
                counts["terminal_values"] += 1
            if age > expiry:
                return
            counts["additional_sale_ranks"] += 1

        if payment is not None and order.lt > payment:
            optional = True
        if not optional and not order.buy and smaller:
            if not order.actor:
                counts["unverified"] += 1
                return
            optional = order.actor in smaller
        if not order.buy and order.amount > params["alpha"] - reserves[0] - held:
            if optional:
                branch(i + 1, reserves, held, True, smaller, expiry)
            else:
                counts["unverified"] += 1
            return

        transition = move(params, reserves, order.buy, order.amount, order.partner)
        if transition is None:
            counts["unverified"] += 1
            if optional:
                branch(i + 1, reserves, held, True, smaller, expiry)
            return
        received, after = transition
        executable = received >= order.minimum
        optional = optional or executable != (order.observed is not None)
        if optional or not executable:
            branch(i + 1, reserves, held, optional, smaller, expiry)
        if executable:
            counts["optional_branches"] += int(optional)
            if not optional and order.buy and received < order.observed:
                smaller = smaller | {order.actor}
            branch(i + 1, after, held, optional, smaller, expiry)

    for rank in range(left, right + 1):
        counts["entry_ranks"] += 1
        entry = move(params, book[rank], True, TON)
        if entry is None:
            counts["unverified"] += 1
            counts["unverified_entry_ranks"] += 1
        elif entry[0] < limit:
            counts["refusals"] += 1
            tree.cash.append(0)
        else:
            branch(rank, entry[1], entry[0], False, frozenset(), None)
    return tree


def compare(tree, claims, outcome, stats):
    counts = tree.counts
    stats.update(counts)
    require(
        (counts["entry_ranks"], counts["refusals"])
        == (outcome.entries, outcome.misses),
        "Independent +35 admission differs",
    )
    if counts["unverified"]:
        require(
            outcome.status == "unknown" and outcome.low is outcome.high is None,
            "A branch without an independent quote was priced",
        )
        stats["unverified_rows"] += 1
        return

    choices = tree.actions
    side = {
        frozenset(): "miss",
        frozenset((EARLY,)): "early",
        frozenset((LATE,)): "wait",
        frozenset((EARLY, LATE)): "both",
    }[frozenset(choices)]
    require(outcome.trigger == side, "Independent +90 trigger decision differs")
    require(
        (outcome.status == "miss") == (side == "miss")
        and outcome.status in ("strict", "bounded", "miss")
        and (
            outcome.status != "strict"
            or not any(ENTRY < c["age"] < expiry for expiry in choices for c in claims)
        ),
        "Independent supported outcome has the wrong evidence class",
    )
    require(
        tree.cash and outcome.low is not None and outcome.high is not None,
        "Missing independently reachable cash",
    )
    low, high = min(tree.cash), max(tree.cash)
    require(
        outcome.low <= low <= high <= outcome.high,
        "Independently reachable amount escaped reported bounds",
    )
    exact = (outcome.low, outcome.high) == (low, high)
    require(
        exact or outcome.status == "bounded", "Supposedly exact payout extrema differ"
    )
    stats["choice_" + side] += 1
    stats["closed"] += 1
    stats["matching_extrema"] += int(exact)


def check(path, claims, outcome, stats: Counter):
    """Audit one old-clock source path against a new-clock result. No archive access."""
    if not outcome.allowed:
        stats["skipped_unavailable"] += 1
        return
    if path.tail and path.tail[0] <= LATE:
        stats["skipped_source_tail"] += 1
        return
    relevant = tuple(claim for claim in claims if claim["age"] <= LATE)
    if any(claim["age"] in (ENTRY, LATE) for claim in relevant):
        stats["skipped_payment_rank_tie"] += 1
        return

    calls = tuple(o for o in path.calls if o.age <= LATE)
    ages = tuple(o.age for o in calls)
    left = bisect_left(ages, ENTRY)
    if len(calls) - left > MAX_AFTER_ENTRY:
        stats["skipped_request_cap"] += 1
        return
    timeline = sorted(
        [(o.lt, o.age) for o in calls]
        + [(claim["lt"], claim["age"]) for claim in relevant]
    )
    require(
        len({lt for lt, _ in timeline}) == len(timeline)
        and ages == tuple(sorted(ages))
        and [age for _, age in timeline] == sorted(age for _, age in timeline)
        and tuple(c["lt"] for c in relevant)
        == tuple(sorted(c["lt"] for c in relevant)),
        "Invalid independent LT/age order",
    )
    right = bisect_right(ages, ENTRY)
    book = book_at_entry(path.p, calls, right)
    x, y = book[bisect_left(ages, DECISION)]
    if move(path.p, (x, y), True, TON) is None:
        stats["skipped_unverified_quote"] += 1
        return
    limit = divide(TON * x * 20, 21 * y)
    tree = walk(path.p, calls, ages, relevant, limit, book, left, right)
    stats["checked"] += 1
    stats["settlement_inputs"] += int(bool(claims))
    stats["settlement_in_scope"] += int(bool(relevant))
    compare(tree, relevant, outcome, stats)
