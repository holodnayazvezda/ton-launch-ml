"""State-dependent clean exit decision. Reprice the buy and every pre-trigger order first."""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections import Counter
from typing import NamedTuple

from . import exit_clock as fixed
from . import response_bounds as rb
from . import response_refine_engine as exact
from . import response_refine_grid_engine as grid
from . import response_refine_range_engine as cover
from .core import TON, encode, require
from .pilot_execution_replay import transact
from .rb_fresh_engine import FreshPath

TRIGGER = 120
EARLY = 125
LATE = 245
TARGET = 200_000_000
CASH = TON + rb.COST
D = 10_000


class Route(NamedTuple):
    i: int
    held: int
    method: str
    early: tuple
    late: tuple


class Result(NamedTuple):
    status: str
    trigger: str
    entries: int
    misses: int
    low: int | None
    high: int | None
    prefix: str
    support: str

    @property
    def allowed(self):
        return self.status != "unavailable"


def quote(p, held, state):
    """Pure hypothetical quote. Never mutate reserves by this check."""
    value, _ = transact(p, state, False, held)
    if value is None:
        raise exact.Missing("unsupported_exit")
    return value - CASH


def point(p, state):
    s, r = state
    x, y = p["alpha"] - s, p["beta"] + r
    return cover.Box(x, x, y, y, x * y, x * y)


def terminal(p, held, boxes):
    fee = D + p["base_fee_bps"]
    low = min((q.vl * held // (q.uh + held)) * D // fee for q in boxes)
    high = max((q.vh * held // (q.ul + held)) * D // fee for q in boxes)
    if low <= 0:
        raise exact.Missing("possible_exit_rounding")
    require(low <= high, "Bad terminal estimate")
    return low - CASH, high - CASH


def split_box(p, held, q):
    """Non-strict gross floor for a sale now and its exact integer complement.

    The immediate net trigger is equivalent to V*held >= gross*(U+held).
    Product bounds prevent losing points near tightly rounded price boundaries.
    """
    gross = cover.ceil((CASH + TARGET) * (D + p["base_fee_bps"]), D)
    early = cover.constrain(
        q.ul,
        min(q.uh, q.vh * held // gross - held, cover.root(held, q.kh * held // gross)),
        max(q.vl, cover.ceil(gross * (q.ul + held), held)),
        q.vh,
        q.kl,
        q.kh,
    )
    late = cover.constrain(
        max(q.ul, q.vl * held // gross - held + 1, cover.root(held, q.kl * held // gross) + 1),
        q.uh,
        q.vl,
        min(q.vh, (gross * (q.uh + held) - 1) // held),
        q.kl,
        q.kh,
    )
    require(early is not None or late is not None, "Lost an entire trigger box")
    return early, late


def expanded(p, held, states, events, work):
    """Exact optional whole-order support, including every cancellation path."""
    current = dict.fromkeys(states)
    used = 0
    for o in events:
        n = len(current)
        if used + n > exact.TRANSITIONS:
            raise exact.Missing("rank_limit")
        if work.direct.used + n > exact.LAUNCH:
            raise exact.Missing("launch_limit")
        used += n
        work.direct.used += n
        after = current.copy()
        for state in current:
            if not o.buy and o.amount > state[0] - held:
                continue
            out, next_state = transact(p, state, o.buy, o.amount, o.partner)
            if out is None:
                raise exact.Missing("unsupported_transition")
            if out < o.minimum:
                continue
            require(next_state[0] >= held, "Sold our own inventory")
            if len(after) >= exact.STATES and next_state not in after:
                raise exact.Missing("state_limit")
            after[next_state] = None
        current = after
        work.direct.peak = max(work.direct.peak, len(current))
    if used + len(current) > exact.TRANSITIONS:
        raise exact.Missing("rank_limit")
    if work.direct.used + len(current) > exact.LAUNCH:
        raise exact.Missing("launch_limit")
    work.direct.used += len(current)
    amounts = {s: quote(p, held, s) for s in current}
    if len(events) <= exact.BRUTE and len(states) * (1 << len(events)) <= 1 << exact.BRUTE:
        reference = set()
        for state in states:
            reference.update(exact.brute(p, held, exact.Prefix(*state, ()), events, {}))
        require(set(amounts.values()) == reference, "Independent optional-order masks differ")
        work.direct.brute += 1
        work.direct.masks += len(states) * (1 << len(events))
    return amounts


def enclosing(p, held, boxes, events, work):
    """Cover every surviving branch with positive virtual reserves and nondecreasing K."""
    used = 0
    boxes = cover.compress(boxes)
    for o in events:
        n = len(boxes)
        if used + n > cover.RANK or work.boxes.used + n > cover.LAUNCH:
            raise exact.Missing("cover_budget")
        used += n
        work.boxes.used += n
        merged = list(boxes)
        for q in boxes:
            result = cover.purchase(p, q, o) if o.buy else cover.sale(p, held, q, o)
            if result is not None:
                require(
                    result.ul > p["alpha"] - p["on_sell_supply"]
                    and result.uh <= p["alpha"] - held
                    and result.vl >= p["beta"]
                    and result.vh < p["beta"] + p["raising_funds"],
                    "State left ordinary support",
                )
                merged.append(result)
        boxes = cover.compress(merged)
        work.boxes.stages += 1
        work.boxes.peak = max(work.boxes.peak, len(boxes))
        work.boxes.compressed += int(len(merged) > cover.BOXES)
    return boxes


def split(p, held, initial, events, work):
    """Never infer one branch's +120 quote from another branch's reserves."""
    try:
        cases = expanded(p, held, [initial], events, work)
    except exact.Missing as issue:
        if str(issue) not in grid.BUDGET:
            raise
        work.checks["trigger_" + str(issue)] += 1
    else:
        yes = tuple(s for s, mark in cases.items() if mark >= TARGET)
        no = tuple(s for s, mark in cases.items() if mark < TARGET)
        work.checks["trigger_states"] += len(cases)
        return "exact", yes, no
    boxes = enclosing(p, held, [point(p, initial)], events, work)
    terminal(p, held, boxes)
    early = []
    late = []
    for box in boxes:
        yes, no = split_box(p, held, box)
        if yes is not None:
            early.append(yes)
        if no is not None:
            late.append(no)
    return "boxes", tuple(early), tuple(late)


def choose(path, i, stop, work):
    """Only orders strictly before +120 enter this computation."""
    outcome = path.at(i, stop)
    if outcome.reason == "miss":
        return Route(i, 0, "miss", (), ())
    if outcome.reason == "known":
        return Route(
            i,
            path.quantity(i),
            "fixed",
            (True,) if outcome.net >= TARGET else (),
            (True,) if outcome.net < TARGET else (),
        )
    if outcome.reason not in ("minimum_changed", "seller_dependency") or outcome.conflict is None:
        raise exact.Missing(outcome.reason)
    held, first, _ = exact.fixed(path, i, stop, outcome.conflict, inventory=False)
    method, yes, no = split(
        path.p, held, (first.supply, first.raised), path.calls[outcome.conflict : stop], work
    )
    return Route(i, held, method, yes, no)


def future_optional(path, route, states, orders, work):
    """An earlier conflict means all later orders remain optional. No branch reconnection."""
    if route.method == "exact":
        try:
            values = expanded(path.p, route.held, states, orders, work)
        except exact.Missing as issue:
            if str(issue) not in grid.BUDGET:
                raise
            work.checks["terminal_" + str(issue)] += 1
            boxes = [point(path.p, s) for s in states]
        else:
            return (min(values.values()), max(values.values())), "exact"
    else:
        boxes = states
    return terminal(path.p, route.held, enclosing(path.p, route.held, boxes, orders, work)), "boxes"


def future_fixed(path, route, indices, work):
    """No prefix conflict. A later one may still permit cancellations."""
    quantity, initial = transact(path.p, path.states[route.i], True, TON)
    require(quantity == route.held, "Entry differs across trigger times")
    parts = []
    for j in indices:
        _, bounds = grid.replay(path.p, initial, quantity, TON, path.calls[route.i : j], work)
        if bounds is None:
            return None, "ranked"
        parts.append(bounds)
    return exact.enclose(parts), "ranked"


def future(path, route, states, stop, t, q, work):
    """An independent fixed-horizon interval is an outer bound for the selected subset."""
    indices = path.indices(t)
    fallback = (q.low, q.high)
    if indices.stop - 1 >= len(path.states):
        require(q.status == "unknown", "Unsupported later instruction was assumed filled")
        return (None, None), "open"
    ranks = len(indices) * len(path.indices(rb.ENTRY))
    if ranks > rb.MAX_PAIRS or ranks * max(1, bisect_right(path.ages, t)) > rb.MAX_STEPS:
        return fallback, "hull"
    if route.method == "fixed":
        result, mode = future_fixed(path, route, indices, work)
    else:
        # Every earlier terminal state is present at the last rank via cancellations.
        last = indices.stop - 1
        try:
            result, mode = future_optional(path, route, states, path.calls[stop:last], work)
        except exact.Missing as err:
            work.checks["optional_" + str(err)] += 1
            if str(err).startswith("unsupported"):
                return (None, None), "open"
            return fallback, "hull"
    if result is None:
        return fallback, "hull"
    if q.low is not None:
        if mode == "exact":
            require(
                q.low <= result[0] <= result[1] <= q.high, "Selected state escaped unconditional support"
            )
        result = grid.interval.intersect(fallback, result)
    return result, mode


def assess(path, early, late, checks):
    entries = path.indices(rb.ENTRY)
    n = len(entries)
    require(
        early.allowed == late.allowed == path.eligible and early[1:4] == late[1:4],
        "Unmatched price or amount at the minute",
    )
    if not early.allowed:
        return Result("unavailable", "unavailable", n, 0, None, None, "unavailable", "unavailable")
    misses = sum(out is not None and out < path.limit for out in (path.quantity(i) for i in entries))
    for q, t in ((early, EARLY), (late, LATE)):
        require(
            q.ranks == n * len(path.indices(t)) and q.misses == misses * len(path.indices(t)),
            "Different refusal on one of the proposed clocks",
        )
    if misses == n:
        return Result("miss", "miss", n, misses, 0, 0, "miss", "miss")
    stop = bisect_left(path.ages, TRIGGER)
    work = grid.Work(checks)
    try:
        if n > rb.MAX_PAIRS or n * max(1, stop) > rb.MAX_STEPS:
            raise exact.Missing("prefix_budget")
        routes = [choose(path, i, stop, work) for i in entries]
    except exact.Missing as issue:
        checks["unknown_" + str(issue)] += 1
        work.close()
        return Result("unknown", "unknown", n, misses, None, None, "unknown", "open")
    accepted = [r for r in routes if r.method != "miss"]
    require(
        len(accepted) + misses == n and all(r.early or r.late for r in accepted),
        "Missing an entry branch",
    )
    both = sum(bool(r.early and r.late) for r in accepted)
    checks["split_entry_ranks"] += both
    early_possible = any(r.early for r in accepted)
    late_possible = any(r.late for r in accepted)
    mode = (
        "boxes"
        if any(r.method == "boxes" for r in accepted)
        else "exact"
        if any(r.method == "exact" for r in accepted)
        else "fixed"
    )
    if not (early_possible and late_possible):
        q, action = (early, "early") if early_possible else (late, "wait")
        work.close()
        return Result(q.status, action, n, misses, q.low, q.high, mode, "uniform")
    results = [(0, 0)] if misses else []
    history = set()
    for r in accepted:
        for selected, t, q in ((r.early, EARLY, early), (r.late, LATE, late)):
            if not selected:
                continue
            result, proof = future(path, r, selected, stop, t, q, work)
            results.append(result)
            history.add(proof)
            checks["branches_" + proof] += 1
    work.close()
    low, high = exact.enclose(results)
    status = "unknown" if low is None else "bounded"
    proof = next(k for k in ("open", "hull", "boxes", "ranked", "exact") if k in history)
    action = "both" if mode != "boxes" or not both else "possible_both"
    return Result(status, action, n, misses, low, high, mode, proof)


def compute():
    records = fixed.rows("ordinary")
    tape = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    states = grid.g.surface.j.o.c.rows()
    checks = Counter()
    body = bytearray()
    for i, (r, s, line) in enumerate(zip(records, states, tape.splitlines(), strict=True)):
        require(
            (r.key, r.t0) == (fixed.dx.A.checksum(s["jetton"]), s["t0"]) and rb.allowed(r.t0),
            "Unmatched prior labels",
        )
        path = FreshPath(json.loads(line), s)
        try:
            outcome = assess(path, r.cells[1], r.cells[-1], checks)
        except ValueError as exc:
            raise ValueError(f"Different response at ordinal {i}") from exc
        body.extend(encode((r.key, r.t0, outcome)))
    require(i + 1 == grid.g.N, "Omitted historical cohort")
    return bytes(body), dict(checks)
