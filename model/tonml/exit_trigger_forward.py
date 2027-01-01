"""One immutable exit rule on an already authenticated archive.

Caller supplies the original FreshPath and, optionally, the clean path and verified row
returned by impact_forward_source.claimed. This adapter does no I/O. It cannot certify
an input archive and must never be used to generate a decision from future records.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from typing import NamedTuple

from . import exit_clock_engine as clock
from . import exit_trigger as trigger
from . import exit_trigger_engine as e
from . import payout_grid_engine as payout
from . import response_bounds as rb
from . import response_grid as g
from .core import TON, require
from .pilot_execution_replay import transact

TIMES = (e.EARLY, e.LATE)


class Trial(NamedTuple):
    outcome: e.Result
    early: g.Cell
    late: g.Cell


class Pair(NamedTuple):
    ordinary: Trial
    conditional: Trial


def evidence(path, clean, row):
    """Check joins and LT order. Verification of state, fees and message commitments is upstream."""
    require(
        path.eligible
        and path.failure == "unsupported_call"
        and path.tail
        and clean.eligible
        and not clean.tail
        and clean.failure is None
        and clean.signal == path.signal
        and clean.limit == path.limit
        and row["observed_only"] is True
        and row["reason"] is None
        and row["static_partner_bps"] in (0, 5000, 6000),
        "Expected already verified payout history",
    )
    claims = row["claims"]
    require(
        claims
        and [list(o[:8]) for o in clean.calls] == [list(v) for v in row["records"]]
        and clean.calls[: len(path.calls)] == path.calls
        and [clean.quantity(i) for i in clean.indices(rb.ENTRY)] == row["outputs"]
        and len(clean.indices(rb.ENTRY)) == len(path.indices(rb.ENTRY))
        and len(clean.indices(rb.EXIT)) == len(path.indices(rb.EXIT)),
        "Different payout launch or price",
    )
    earlier = 0
    for q in claims:
        require(
            type(q["age"]) is int
            and 0 <= q["age"] < rb.EXIT
            and q["age"] != rb.ENTRY
            and type(q["lt"]) is int
            and earlier < q["lt"]
            and type(q["amount"]) is int
            and q["amount"] >= 0
            and (q["before"] == q["after"]) == (q["amount"] == 0),
            "Ineligible or unordered payment",
        )
        earlier = q["lt"]
    timeline = sorted([(o.lt, o.age) for o in clean.calls] + [(q["lt"], q["age"]) for q in claims])
    require(
        len({t for t, _ in timeline}) == len(timeline)
        and [a for _, a in timeline] == path.ages
        and len({q["tx"] for q in claims}) == len(claims),
        "Different archived payment sequence",
    )
    return claims


def choice(path, i, stop, first, work):
    """Carry the entire optional support through the age-120 observation boundary."""
    if first is None or first["age"] >= e.TRIGGER:
        return e.choose(path, i, stop, work)
    units, start = transact(path.p, path.states[i], True, TON)
    if units is None:
        raise e.exact.Missing("entry_branch")
    if units < path.limit:
        return e.Route(i, 0, "miss", (), ())
    before = path.calls[i:stop]
    state, k, why = payout.stop_before(path.p, start, units, before, first["lt"])
    if state is None:
        raise e.exact.Missing(why)
    # Even when no further order precedes +120, later orders can now be cancelled.
    mode, early, late = e.split(path.p, units, state, before[k:], work)
    return e.Route(i, units, mode, early, late)


def terminal(path, route, selected, stop, t, q, work, first, tied):
    if t == e.EARLY and tied:
        require(q.status == "unknown", "Unverified timing of receipt")
        return (None, None), "open"
    if route.method != "fixed" or first is None or first["age"] >= t:
        return e.future(path, route, selected, stop, t, q, work)
    # No earlier disagreement. A later payment stops the mandatory prefix at its actual LT.
    exits = path.indices(t)
    ranks = len(path.indices(rb.ENTRY)) * len(exits)
    if ranks > rb.MAX_PAIRS or ranks * max(1, bisect_right(path.ages, t)) > rb.MAX_STEPS:
        return (q.low, q.high), "hull"
    units, start = transact(path.p, path.states[route.i], True, TON)
    require(units == route.held, "Entry amount changed")
    parts = []
    for j in exits:
        value = payout.outcome(path.p, start, units, TON, path.calls[route.i : j], first["lt"], work)
        if value is None:
            return (q.low, q.high), "hull"
        parts.append(value)
    result = e.exact.enclose(parts)
    if q.low is not None:
        result = e.grid.interval.intersect((q.low, q.high), result)
    return result, "ranked"


def adaptive(path, early, late, claims, checks):
    entries = path.indices(rb.ENTRY)
    n = len(entries)
    first = next((x for x in claims if x["age"] > rb.ENTRY), None)
    tied = any(x["age"] == e.EARLY for x in claims)
    if first is None:
        return e.assess(path, early, late, checks)
    misses = sum(out is not None and out < path.limit for out in (path.quantity(i) for i in entries))
    require(
        early.allowed
        and late.allowed
        and early[1:4] == late[1:4]
        and late.min_out == path.limit
        and all(q.misses * n == misses * q.ranks for q in (early, late)),
        "Different payout entry marks",
    )
    if misses == n:
        return e.Result("miss", "miss", n, misses, 0, 0, "miss", "miss")
    stop = bisect_left(path.ages, e.TRIGGER)
    work = e.grid.Work(checks)
    try:
        if n > rb.MAX_PAIRS or n * max(1, stop) > rb.MAX_STEPS:
            raise e.exact.Missing("prefix_budget")
        routes = [choice(path, i, stop, first, work) for i in entries]
    except e.exact.Missing as issue:
        checks["unknown_" + str(issue)] += 1
        work.close()
        return e.Result("unknown", "unknown", n, misses, None, None, "unknown", "open")
    accepted = [r for r in routes if r.method != "miss"]
    require(len(accepted) + misses == n and all(r.early or r.late for r in accepted), "Missing entry")
    sides = {kind for r in accepted for kind, states in (("early", r.early), ("wait", r.late)) if states}
    mode = next(m for m in ("boxes", "exact", "fixed") if any(r.method == m for r in accepted))
    if len(sides) == 1:
        side = sides.pop()
        q = early if side == "early" else late
        work.close()
        require(
            q.status != "strict" or (side == "early" and first["age"] > e.EARLY),
            "Assumed payout credited as strict",
        )
        return e.Result(q.status, side, n, misses, q.low, q.high, mode, "uniform")
    results = [(0, 0)] if misses else []
    techniques = set()
    for r in accepted:
        for t, q, selected in ((e.EARLY, early, r.early), (e.LATE, late, r.late)):
            if not selected:
                continue
            result, method = terminal(path, r, selected, stop, t, q, work, first, tied)
            results.append(result)
            techniques.add(method)
    work.close()
    low, high = e.exact.enclose(results)
    proof = next(k for k in ("open", "hull", "boxes", "ranked", "exact") if k in techniques)
    dual = (
        "possible_both" if any(r.method == "boxes" and r.early and r.late for r in accepted) else "both"
    )
    return e.Result("unknown" if low is None else "bounded", dual, n, misses, low, high, mode, proof)


def reconcile_tie(q, late, claims):
    """A pre-entry observation can establish refusals even if settlement time obscures +125."""
    if q.misses * late.ranks == late.misses * q.ranks:
        return q
    require(
        any(x["age"] == e.EARLY for x in claims)
        and q.status == "unknown"
        and q.misses * late.ranks < late.misses * q.ranks
        and late.misses * q.ranks % late.ranks == 0,
        "Different +125 refused entry",
    )
    rejected = late.misses * q.ranks // late.ranks
    if rejected == q.ranks:
        return q._replace(status="miss", misses=rejected, open_ranks=0, low=0, high=0)
    return q._replace(misses=rejected, open_ranks=q.ranks - rejected)


def checked(path, result):
    for q in (result.early, result.late):
        g.validate(q, TON)
    trigger.validate(trigger.Record("", 0, *result))
    require(len(path.indices(rb.ENTRY)) == result.outcome.entries, "Mismatched trigger rows")
    return result


def one(path, clean=None, row=None):
    """Return ordinary and sensitivity labels. Arguments must already be fully authenticated.

    `path` is the response path with all unresolved calls preserved. Only pass clean and row
    together from a successful impact_forward_source.claimed check. No estimated wallet cash.
    """
    require((clean is None) == (row is None), "Incomplete paired payout evidence")
    claims = evidence(path, clean, row) if clean is not None else []
    fixed = [clock.ordinary(clock.Window(path, t), Counter()) for t in TIMES]
    early, late = [v[1] for v in fixed]
    ordinary = checked(path, Trial(e.assess(path, early, late, Counter()), early, late))
    if not claims:
        return Pair(ordinary, ordinary)
    a, b = [
        clock.sensitivity(clean, t, cells, claims, Counter())
        for t, cells in zip(TIMES, fixed, strict=True)
    ]
    a = reconcile_tie(a, b, claims)
    outcome = adaptive(clean, a, b, claims, Counter())
    conditional = checked(clean, Trial(outcome, a, b))
    if ordinary.outcome.status != "unknown":
        prev = ordinary.outcome
        require(
            (prev.status, prev.trigger, prev.low, prev.high)
            == (outcome.status, outcome.trigger, outcome.low, outcome.high),
            "Payout changed an already closed route",
        )
    return Pair(ordinary, conditional)
