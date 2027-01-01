"""One replay per rank and amount, followed by deterministic price filters.

Independent from the 1 TON response implementation after reading and verifying
each request and the corresponding real balances. Includes exact small-suffix
checks. Uses no forecasts and accepts no live network calls.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import product

from . import response_bounds as rb
from . import response_grid as g
from . import sizes
from . import wallet_limits as bounds
from .core import encode, require
from .pilot_execution_replay import transact
from .response_bounds_replay import Path

o = g.surface.j.o


def exact(p, state, units, size, events, first):
    """Enumerate all allowed order subsets from an initial conflict for a small suffix."""
    for include in product((False, True), repeat=len(events) - first):
        current = state
        for n, event in enumerate(events):
            if n >= first and not include[n - first]:
                continue
            received, after = transact(p, current, event.buy, event.amount, event.partner)
            if received is None or after[0] < units:
                require(n >= first, "Invalid fixed prefix during enumeration")
                break
            if received >= event.minimum:
                current = after
        else:
            sell, _ = transact(p, current, False, units)
            require(sell is not None, "Infeasible sale in enclosed scenario")
            yield sell - size - g.COST


def replay(p, initial, units, size, calls, checks):
    """A low balance after an altered buy creates a seller dependency."""
    state = initial
    reduced = set()
    problem = None
    for pos, order in enumerate(calls):
        if not order.buy and (order.actor in reduced or (not order.actor and reduced)):
            if not order.actor:
                return None, "unknown_seller"
            problem = pos
            break
        amount, next_state = transact(p, state, order.buy, order.amount, order.partner)
        if amount is None or next_state[0] < units:
            return None, "request_branch"
        if (amount >= order.minimum) != (order.observed is not None):
            problem = pos
            break
        if order.observed is not None:
            if order.buy and amount < order.observed:
                reduced.add(order.actor)
            state = next_state
    if problem is None:
        sale, _ = transact(p, state, False, units)
        if sale is None:
            return None, "exit_branch"
        cash = sale - size - g.COST
        return (cash, cash), "known"
    curve = bounds.Curve(**p)
    start = bounds.Position(curve.alpha - initial[0], curve.beta + initial[1], units)
    orders = [bounds.Order(*order[:8]) for order in calls]
    enclosure = bounds.limits(
        curve,
        start,
        orders,
        optional_buys=True,
        fixed_before=orders[problem].lt,
        cost_basis=size + g.COST,
    )
    if enclosure.reason is not None:
        return None, enclosure.reason
    if len(orders) - problem <= 7 and checks["checked"] < 256:
        checks["checked"] += 1
        found = 0
        for value in exact(p, initial, units, size, calls, problem):
            require(enclosure.lower <= value <= enclosure.upper, "Enclosure misses feasible quote")
            found += 1
        require(found, "Empty enumerated region")
        checks["values"] += found
    return (enclosure.lower, enclosure.upper), "bounded"


def amount(path, size, checks):
    """Treat price refusals as zero before any optional charge, never as unknown fills."""
    entries, exits = path.indices(65), path.indices(245)
    ranks = len(entries) * len(exits)
    s = path.signal
    eligible, x, y, credit, limits = o.em.context(s, size, g.surface.LIMITS)
    if not eligible:
        return (g.Cell("unavailable", None, False, None, ranks, 0, ranks, None, None),) * len(g.CAPS)
    cap = o.p.entry_ratio(s, size)
    checks["eligible"] += 1
    current, _ = transact(path.p, (s["s60"], s["r60"]), True, size)
    for (minimum, visible, blocked), b in zip(limits, g.CAPS, strict=True):
        den = y * (10000 + b)
        require(
            type(minimum) is int
            and minimum == (size * x * 10000 + den - 1) // den
            and visible == (current >= minimum)
            and not (blocked and visible),
            "Inconsistent price at decision",
        )
    too_many = ranks > rb.MAX_PAIRS or ranks * max(1, len(path.ages)) > rb.MAX_STEPS
    misses = [0] * 3
    unknown = [0] * 3
    low = [None] * 3
    high = [None] * 3
    single = False
    for i in entries:
        units, entry = (
            transact(path.p, path.states[i], True, size) if i < len(path.states) else (None, None)
        )
        if units is None:
            if i == entries.start and i < len(path.states):
                require(cap is None, "Missing price agreement")
            for k in range(3):
                unknown[k] += len(exits)
            continue
        require(entry[1] - path.states[i][1] == credit, "Inconsistent initial amount")
        start = 3
        for k, ((minimum, _, blocked), ratio) in enumerate(zip(limits, g.surface.LIMITS, strict=True)):
            passed = units >= minimum
            require(not (blocked and passed), "Physically impossible unit quote")
            if i == entries.start:
                require(passed == o.p.within(cap, *ratio), "Different quoted price")
                checks["prices"] += 1
            if passed:
                start = min(start, k)
            else:
                misses[k] += len(exits)
        if start == 3:
            continue
        if too_many:
            for k in range(start, 3):
                unknown[k] += len(exits)
            continue
        for j in exits:
            require(i <= j, "Exit before entry")
            if j >= len(path.states):
                result, reason = None, "end_not_observed"
            else:
                result, reason = replay(path.p, entry, units, size, path.calls[i:j], checks)
            checks["rank_replays"] += 1
            if ranks == 1 and reason == "known":
                single = True
            for k in range(start, 3):
                if result is None:
                    unknown[k] += 1
                else:
                    l, h = result
                    low[k] = l if low[k] is None else min(low[k], l)
                    high[k] = h if high[k] is None else max(high[k], h)
    output = []
    for k, (minimum, visible, blocked) in enumerate(limits):
        a, b = low[k], high[k]
        if unknown[k]:
            status = "unknown"
            a = b = None
        elif misses[k] == ranks:
            status = "miss"
            a = b = 0
        else:
            status = "strict" if single else "bounded"
            if misses[k]:
                a, b = min(0, a), max(0, b)
        output.append(g.Cell(status, minimum, visible, blocked, ranks, misses[k], unknown[k], a, b))
    return tuple(output)


def one(path, checks):
    cells = tuple(q for size in g.SIZES for q in amount(path, size, checks[size]))
    g.check_row(cells)
    return cells


def reconcile(ref, cells):
    a = cells[3 * g.surface.ANCHOR + 1]
    require(
        a.status == (ref["status"] if ref["eligible"] else "unavailable")
        and (a.min_out, a.visible, a.ranks, a.misses, a.open_ranks, a.low, a.high)
        == tuple(
            ref[k]
            for k in ("min_out_raw", "visible", "ranks", "misses", "open_ranks", "low_nt", "high_nt")
        ),
        "Different anchor response",
    )
    if a.status == "strict":
        require(a.low == ref["strict_nt"], "Strict value diverged")


def compute():
    g.design()
    raw = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    reference = rb.rows()
    labels = sizes.load_rows()
    all_states = o.c.rows()
    checks = {size: Counter() for size in g.SIZES}
    result = bytearray()
    require(
        len(labels) == len(sizes.SIZES) * g.N and tuple(sizes.SIZES) == g.SIZES[:4],
        "Different early sizes",
    )
    for n, (line, s, label) in enumerate(zip(raw.splitlines(), all_states, reference, strict=True)):
        old = labels[n * 4 : (n + 1) * 4]
        path = Path(json.loads(line), s, old[-1])
        require(s["jetton"] == label["jetton"] and s["t0"] == label["t0"], "Anchor field mismatch")
        try:
            cells = one(path, checks)
            reconcile(label, cells)
            for i, small in enumerate(old):
                size = g.SIZES[i]
                require(
                    small["size_nanoton"] == size
                    and small["t0"] == s["t0"]
                    and small["jetton"] == s["jetton"]
                    and bool(small["eligible"]) == cells[i * 3].allowed,
                    "Small stake clock or eligibility changed",
                )
                for q in cells[i * 3 : i * 3 + 3]:
                    if q.status == "strict":
                        require(q.low == small["strict180"], "Difference from uncapped strict reference")
                        checks[size]["known_prices"] += 1
        except ValueError as exc:
            raise ValueError(f"Mismatch on original activation #{n} {s['jetton']}") from exc
        result.extend(encode([s["jetton"], s["t0"], cells]))
        if (n + 1) % 2000 == 0:
            print("Validated", n + 1, flush=True)
    require(n + 1 == g.N, "Missing original launch")
    return bytes(result), {str(k): dict(v) for k, v in checks.items()}
