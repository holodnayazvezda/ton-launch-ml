"""An explicitly conditional scenario in which a fee settlement preserves the ordinary curve.

Discontinue the mandatory sequence at the earliest dependent request or
first affected settlement. After that point, every order is optional. No
wallet-level execution, new traders, creditor budgets or payouts are inferred.
"""

from __future__ import annotations

from bisect import bisect_left

from . import response_bounds as rb
from . import response_grid as g
from . import response_refine_engine as exact
from . import response_refine_grid as refined
from . import response_refine_grid_engine as engine
from . import response_support as s
from .core import TON, require
from .pilot_execution_replay import transact


def stop_before(p, state, held, calls, last):
    """First *possible* response. Unknown mandatory transitions remain unsupported."""
    fewer = set()
    for i, r in enumerate(calls):
        if r.lt > last:
            return state, i, "payout"
        require(r.lt != last, "Settlement can't share LT with a trade")
        if not r.buy and fewer:
            if not r.actor:
                return None, i, "missing_seller"
            if r.actor in fewer:
                return state, i, "seller"
        out, after = transact(p, state, r.buy, r.amount, r.partner)
        if out is None or after[0] < held:
            return None, i, "outside"
        if (out >= r.minimum) != (r.observed is not None):
            return state, i, "minimum"
        if r.observed is not None:
            if r.buy and out < r.observed:
                fewer.add(r.actor)
            state = after
    return state, len(calls), "terminal"


def outcome(p, state, held, z, orders, first, work):
    start, n, why = stop_before(p, state, held, orders, first)
    work.checks[why] += 1
    if start is None:
        return None
    if n == len(orders):
        amount, _ = transact(p, start, False, held)
        if amount is None:
            work.checks["no_exit"] += 1
            return None
        net = amount - z - rb.COST
        return net, net
    return engine.prove(p, held, exact.Prefix(*start, ()), orders[n:], z, None, work)


def quote(path, z, prior, first, stats):
    shown, _, _, _, prices = g.surface.j.o.em.context(path.signal, z, g.surface.LIMITS)
    require(all(r.allowed == shown for r in prior), "Previous availability changed")
    if not shown:
        return prior
    require(
        all((q.min_out, q.visible, q.blocked) == tuple(r) for q, r in zip(prior, prices, strict=True)),
        "Entry limits changed",
    )
    entries = path.indices(65)
    exits = path.indices(245)
    ranks = len(entries) * len(exits)
    require(ranks == prior[0].ranks, "Removed trade at tie")
    if ranks > rb.MAX_PAIRS or ranks * max(1, len(path.ages)) > rb.MAX_STEPS:
        stats["over_budget"] += 1
        return prior
    work = engine.Work(stats)
    outcomes = []
    for i in entries:
        held, order = transact(path.p, path.states[i], True, z)
        if held is None:
            outcomes.extend((0, None) for _ in exits)
            continue
        band = next((k for k, q in enumerate(prior) if held >= q.min_out), 3)
        require(
            not any(q.blocked for q in prior[band:]), "Infeasible price after settlement reconstruction"
        )
        if band < 3:
            outcomes.extend(
                (band, outcome(path.p, order, held, z, path.calls[i:j], first, work)) for j in exits
            )
    work.close()
    out = []
    for k, q in enumerate(prior):
        valid = [v for band, v in outcomes if band <= k]
        misses = ranks - len(valid)
        unbound = valid.count(None)
        if not valid:
            result = q._replace(status="miss", misses=ranks, open_ranks=0, low=0, high=0)
        elif unbound:
            result = q._replace(status="unknown", misses=misses, open_ranks=unbound, low=None, high=None)
        else:
            if misses:
                valid.append((0, 0))
            lo, hi = exact.enclose(valid)
            result = q._replace(status="bounded", misses=misses, open_ranks=0, low=lo, high=hi)
        out.append(result)
    return tuple(out)


def fee(raised_before, raised_after, buy, amount, out):
    charge = amount - (raised_after - raised_before) if buy else raised_before - raised_after - out
    require(charge >= 0, "Negative gross fee")
    return charge


def share(value, bps, op):
    """Only for the ordinary, no-referrer, no-request-partner payment branch."""
    static = value * bps // 10000
    creator = value - value * 20 // 100 - static
    require(min(static, creator) >= 0, "Negative fee share")
    return creator if op == s.opcode(s.CREATOR) else static


def payment(path, row, first, ref):
    if ref.status in ("miss", "unavailable"):
        return "no_entry", None
    if len(path.indices(65)) > 1:
        return "entry_tie", None
    i = path.indices(65).start
    held, entry = transact(path.p, path.states[i], True, TON)
    if held is None:
        return "unknown_entry", None
    require(held >= ref.min_out, "Unexpected cap refusal")
    last = first["lt"]
    op = first["opcode"]
    bps = row["static_partner_bps"]
    previous = max((q["lt"] for q in row["claims"] if q["lt"] < last and q["opcode"] == op), default=-1)
    j = bisect_left([x.lt for x in path.calls], last)
    require(j >= i and all(x.lt != previous for x in path.calls), "Bad fee boundary")
    source = path.calls[:j]
    if any(x.partner and x.lt > previous for x in source):
        return "affiliate", None
    total = early = 0
    for pos, x in enumerate(source):
        if x.lt > previous and x.observed is not None:
            v = fee(path.states[pos][1], x.raised, x.buy, x.amount, x.observed)
            total += share(v, bps, op)
            if pos < i:
                early = total
    require(total == first["amount"], "Observed amount inconsistent with original accrual")
    final, _, why = stop_before(path.p, entry, held, path.calls[i:j], last)
    if why != "terminal":
        return "earlier_" + why, None
    updated = early + share(fee(path.states[i][1], entry[1], True, TON, held), bps, op)
    state = entry
    for x in path.calls[i:j]:
        out, next_state = transact(path.p, state, x.buy, x.amount, x.partner)
        require(
            out is not None and (out >= x.minimum) == (x.observed is not None), "Changed replay path"
        )
        if x.observed is not None:
            updated += share(fee(state[1], next_state[1], x.buy, x.amount, out), bps, op)
            state = next_state
    require(state == final, "Final fee state changed")
    return "counted", updated - total


def validate(previous, current, *, later):
    g.check_row(current)
    for old, new in zip(previous, current, strict=True):
        if old.status != "unknown":
            require(new == old, "Changed a closed result")
        else:
            require(
                new[1:5] == old[1:5]
                and new.misses >= old.misses
                and new.open_ranks <= old.open_ranks
                and (not later or new.status != "strict"),
                "Changed settlement terms or promoted a conditional result",
            )
    return current


def project(path, row, previous, stats):
    post = [v for v in row["claims"] if v["age"] > rb.ENTRY]
    if not post:
        return validate(previous, refined.one(path), later=False), None
    first = post[0]
    for v in post:
        require(
            rb.ENTRY < v["age"] < rb.EXIT
            and all(
                (o.lt < v["lt"] and o.age <= v["age"]) or (o.lt > v["lt"] and o.age >= v["age"])
                for o in path.calls
            ),
            "Settlement clock disagreement",
        )
    revised = tuple(
        q
        for j, z in enumerate(g.SIZES)
        for q in quote(path, z, previous[3 * j : 3 * j + 3], first["lt"], stats[z])
    )
    validate(previous, revised, later=True)
    return revised, payment(path, row, first, revised[10])
