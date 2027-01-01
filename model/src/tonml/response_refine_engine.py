"""Exact integer subsets after the first response conflict. No account or transport client."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

from . import response_bounds as rb
from . import wallet_limits as first
from .core import TON, require
from .pilot_execution_replay import transact

STATES = 4096
TRANSITIONS = 32768
LAUNCH = 131072
BRUTE = 8


@dataclass
class Work:
    used: int = 0
    peak: int = 0
    brute: int = 0
    masks: int = 0
    supply_rejections: int = 0
    balance_rejections: int = 0
    minima: int = 0


class Evidence(NamedTuple):
    low: int | None
    high: int | None
    reason: str
    distinct: int = 0


class Prefix(NamedTuple):
    supply: int
    raised: int
    balances: tuple[int, ...]


class Missing(Exception):
    """Stop the complete rank; never report bounds from a subset of branches."""


def historic(calls, i, j):
    """Conditional scenario only. No external credits, atomic receipts in master order."""
    sellers = sorted({o.actor for o in calls[:j] if not o.buy})
    if 0 in sellers:
        raise Missing("unknown_seller")
    who = {a: n for n, a in enumerate(sellers)}
    coins = [0] * len(sellers)
    initial = ()
    for k, o in enumerate(calls[:j]):
        if k == i:
            initial = tuple(coins)
        if k >= i and not o.actor and sellers:
            raise Missing("unverified_actor")
        if not o.buy and coins[who[o.actor]] < o.amount:
            raise Missing("external_funding_possible")
        if o.observed is not None and o.actor in who:
            coins[who[o.actor]] += o.observed if o.buy else -o.amount
    return who, tuple(coins) if i == j else initial


def fixed(path, i, j, start, *, inventory):
    """Reprice until, but excluding, the first conflict. The rest can be cancelled."""
    if inventory:
        sellers, balances = historic(path.calls, i, j)
    else:
        sellers, balances = {}, ()
    held, state = transact(path.p, path.states[i], True, TON)
    require(held is not None and held >= path.limit, "Cannot infer an entry before the cap")
    coins = list(balances)
    for o in path.calls[i:start]:
        if inventory and not o.buy and coins[sellers[o.actor]] < o.amount:
            raise Missing("fixed_inventory_short")
        out, after = transact(path.p, state, o.buy, o.amount, o.partner)
        require(
            out is not None and after[0] >= held and (out >= o.minimum) == (o.observed is not None),
            "Contradiction before conflict",
        )
        if o.observed is not None:
            state = after
            if o.actor in sellers:
                coins[sellers[o.actor]] += out if o.buy else -o.amount
    require(
        all(v >= 0 for v in coins) and sum(coins) <= state[0] - held,
        "Inconsistent wallet inventory before first conflict",
    )
    return held, Prefix(*state, tuple(coins)), sellers


def distinct(p, held, initial, events, sellers, work):
    """Cancellation preserves the current state. Every feasible fill inserts one new state."""
    states = {initial: None}
    local = 0
    work.peak = max(work.peak, 1)
    for o in events:
        n = len(states)
        if local + n > TRANSITIONS:
            raise Missing("rank_limit")
        if work.used + n > LAUNCH:
            raise Missing("launch_limit")
        local += n
        work.used += n
        children = states.copy()
        idx = sellers.get(o.actor)
        for supply, raised, balances in states:
            if not o.buy:
                if o.amount > supply - held:
                    work.supply_rejections += 1
                    continue
                if idx is not None and o.amount > balances[idx]:
                    work.balance_rejections += 1
                    continue
            out, after = transact(p, (supply, raised), o.buy, o.amount, o.partner)
            if out is None:
                # A potentially graduating branch cannot be assumed to fail its minimum.
                raise Missing("unsupported_transition")
            if out < o.minimum:
                work.minima += 1
                continue
            updated = balances
            if idx is not None:
                v = balances[idx] + (out if o.buy else -o.amount)
                require(v >= 0, "Negative conditional balance")
                updated = (*balances[:idx], v, *balances[idx + 1 :])
            require(after[0] >= held and sum(updated) <= after[0] - held, "Borrowed trader inventory")
            key = (*after, updated)
            if len(children) >= STATES and key not in children:
                raise Missing("state_limit")
            children[key] = None
        states = children
        work.peak = max(work.peak, len(states))
    if local + len(states) > TRANSITIONS:
        raise Missing("rank_limit")
    if work.used + len(states) > LAUNCH:
        raise Missing("launch_limit")
    work.used += len(states)
    cash = set()
    for supply, raised, _ in states:
        result, _ = transact(p, (supply, raised), False, held)
        if result is None:
            raise Missing("unsupported_exit")
        cash.add(result - TON - rb.COST)
    require(cash and min(cash) > -(TON + rb.COST), "Invalid terminal amount")
    return cash


def brute(p, held, initial, events, sellers):
    """Second arithmetic, full independent cancellation masks and direct inventory ledger."""
    curve = first.Curve(**p)
    result = set()
    for bits in product((False, True), repeat=len(events)):
        ledger = dict(zip(sellers, initial.balances, strict=True))
        u, v = curve.alpha - initial.supply, curve.beta + initial.raised
        for send, o in zip(bits, events, strict=True):
            if not send:
                continue
            if not o.buy and (
                u + o.amount > curve.alpha - held or (o.actor in ledger and ledger[o.actor] < o.amount)
            ):
                break
            quote, a, b = first._single(curve, u, v, o)
            require(quote > 0 and first._ordinary(curve, a, b), "Unsupported state in exact support")
            if quote >= o.minimum:
                u, v = a, b
                if o.actor in ledger:
                    ledger[o.actor] += quote if o.buy else -o.amount
        else:
            amount = (v * held // (u + held)) * 10000 // (10000 + curve.base_fee_bps)
            require(amount > 0, "Unquotable exact terminal")
            result.add(amount - TON - rb.COST)
    return result


def refine(path, i, j, replay, work, *, inventory):
    """One exact rank. An incomplete investigation can never narrow the original interval."""
    cut = replay.conflict
    require(
        replay.reason in ("minimum_changed", "seller_dependency")
        and cut is not None
        and i <= cut < j <= len(path.calls),
        "Wrong cancellation boundary",
    )
    try:
        held, initial, sellers = fixed(path, i, j, cut, inventory=inventory)
        events = path.calls[cut:j]
        amounts = distinct(path.p, held, initial, events, sellers, work)
        if len(events) <= BRUTE:
            require(
                amounts == brute(path.p, held, initial, events, sellers),
                "Exact support differs from independent mask enumeration",
            )
            work.brute += 1
            work.masks += 1 << len(events)
        return Evidence(min(amounts), max(amounts), "complete", len(amounts))
    except Missing as error:
        return Evidence(None, None, str(error))


def enclose(parts):
    if not parts or any(lo is None or hi is None for lo, hi in parts):
        return None, None
    return min(a for a, _ in parts), max(b for _, b in parts)


def projection(path, label, checks):
    """Apply the exact law to closed conflicts and purely geometric open rectangles only."""
    original = (label["low_nt"], label["high_nt"])
    item = {
        "jetton": label["jetton"],
        "t0": label["t0"],
        "base_status": label["status"],
        "base_low_nt": original[0],
        "base_high_nt": original[1],
        "low_nt": original[0],
        "high_nt": original[1],
        "proof": "unchanged",
        "ranks": label["ranks"],
        "exact_ranks": 0,
        "conflict_ranks": 0,
        "failure_counts": {},
        "flow_reason": "not_tested",
        "flow_low_nt": None,
        "flow_high_nt": None,
    }
    geometric = {"possible_graduation", "possible_exit_rounding", "infeasible_fixed_sale"}
    if label["status"] in ("strict", "miss") or (
        label["status"] == "unknown" and not geometric.intersection(label["reason_counts"])
    ):
        return item
    entries = path.indices(rb.ENTRY)
    exits = path.indices(rb.EXIT)
    require(len(entries) * len(exits) == label["ranks"], "Changed rank count")
    prior = []
    primary = []
    diagnostic = []
    failures = Counter()
    flow_failures = Counter()
    principal = Work()
    flow = Work()
    scenarios = []
    for i, j in product(entries, exits):
        outcome = path.at(i, j)
        old = path.enclose(i, j, outcome)
        prev = (old.lower, old.upper)
        prior.append(prev)
        conflict = outcome.reason in ("minimum_changed", "seller_dependency")
        scenarios.append((i, j, outcome, prev, conflict))
        if not conflict:
            primary.append(prev)
            continue
        item["conflict_ranks"] += 1
        exact = refine(path, i, j, outcome, principal, inventory=False)
        if exact.reason != "complete":
            failures[exact.reason] += 1
            primary.append(prev)
        else:
            if prev[0] is not None:
                require(
                    prev[0] <= exact.low <= exact.high <= prev[1],
                    "An exact trajectory escaped the outer enclosure",
                )
            else:
                require(old.reason in geometric, "Cannot replace missing instructions")
            item["exact_ranks"] += 1
            primary.append((exact.low, exact.high))
            checks["exact_distinct_terminal_amounts"] += exact.distinct
    require(enclose(prior) == original, "Old rank hull differs from frozen labels")
    low, high = enclose(primary)
    if low is not None:
        require(low <= high and (not label["misses"] or low <= 0 <= high), "Lost mixed-rank refusal")
        if original[0] is None:
            item["proof"] = "newly_bounded"
        elif (low, high) != original:
            require(original[0] <= low <= high <= original[1], "Widened interval")
            item["proof"] = "tightened"
        item.update(low_nt=low, high_nt=high)
    item["failure_counts"] = dict(failures)
    if item["conflict_ranks"]:
        for (i, j, outcome, prev, conflict), confirmed in zip(scenarios, primary, strict=True):
            if conflict:
                horizon = refine(path, i, j, outcome, flow, inventory=True)
                if horizon.reason != "complete":
                    flow_failures[horizon.reason] += 1
                    continue
                if confirmed[0] is not None:
                    require(
                        confirmed[0] <= horizon.low <= horizon.high <= confirmed[1],
                        "Inventory diagnostic escaped the transfer-agnostic hull",
                    )
                diagnostic.append((horizon.low, horizon.high))
            elif outcome.reason == "known":
                try:
                    fixed(path, i, j, j, inventory=True)
                except Missing as issue:
                    flow_failures[str(issue)] += 1
                else:
                    diagnostic.append(prev)
            elif outcome.reason == "miss":
                diagnostic.append(prev)
            else:
                flow_failures["open_rank"] += 1
        if not flow_failures:
            a, b = enclose(diagnostic)
            require(
                a is not None
                and len(diagnostic) == label["ranks"]
                and (not label["misses"] or a <= 0 <= b),
                "Incomplete inventory analysis",
            )
            item.update(flow_reason="conditional_only", flow_low_nt=a, flow_high_nt=b)
        else:
            item["flow_reason"] = next(iter(flow_failures))
    for k, v in flow_failures.items():
        checks["flow_failed_" + k] += v
    for tag, budget in (("primary", principal), ("flow", flow)):
        for name, value in vars(budget).items():
            key = tag + "_" + name
            if name == "peak":
                checks[key] = max(checks[key], value)
            else:
                checks[key] += value
    return item
