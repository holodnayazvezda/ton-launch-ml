"""Amend eligible geometric bounds for all TON amounts without inferring user behaviour."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from . import response_bounds as rb
from . import response_grid as g
from . import response_grid_replay as old
from . import response_refine_engine as exact
from . import response_refine_range as interval
from . import response_refine_range_engine as cover
from .core import TON, require
from .pilot_execution_replay import transact

GEOMETRY = frozenset(("possible_graduation", "possible_exit_rounding", "infeasible_fixed_sale"))
BUDGET = frozenset(("state_limit", "rank_limit", "launch_limit"))


@dataclass
class Work:
    """One budget per stake. Results for one rank apply to every accepting cap."""

    checks: Counter
    direct: exact.Work = field(default_factory=exact.Work)
    boxes: cover.Work = field(default_factory=cover.Work)

    def close(self):
        for label, item in (("direct", self.direct), ("boxes", self.boxes)):
            for name, value in vars(item).items():
                key = label + "_" + name
                if name == "peak":
                    self.checks[key] = max(self.checks[key], value)
                else:
                    self.checks[key] += value


def prefix(p, held, state, orders):
    """Retain the mandatory repriced sequence up to, but excluding, the first conflict."""
    fewer = set()
    for k, item in enumerate(orders):
        if not item.buy and item.actor in fewer:
            return exact.Prefix(*state, ()), orders[k:]
        require(item.buy or item.actor or not fewer, "Cannot infer missing seller")
        out, changed = transact(p, state, item.buy, item.amount, item.partner)
        require(out is not None and changed[0] >= held, "Unmodelled mandatory transition")
        if (out >= item.minimum) != (item.observed is not None):
            return exact.Prefix(*state, ()), orders[k:]
        if item.observed is not None:
            if item.buy and out < item.observed:
                fewer.add(item.actor)
            state = changed
    raise ValueError("No matching conflict in repriced order sequence")


def shift(observed, size):
    """Both frozen engines return net after a 1 TON debit. No rescaling of the cash received."""
    return tuple(value + TON - size for value in observed)


def prove(p, held, initial, events, size, prior, work):
    """Intersect complete supports only. A partial set of possible values is never a bound."""
    trial = None
    status = None
    checks = work.checks
    checks["conflicts"] += 1
    try:
        cash = exact.distinct(p, held, initial, events, {}, work.direct)
    except exact.Missing as issue:
        status = str(issue)
        checks["exact_" + status] += 1
    else:
        if len(events) <= exact.BRUTE:
            require(
                cash == exact.brute(p, held, initial, events, {}),
                "Direct support differs from order masks",
            )
            work.direct.brute += 1
            work.direct.masks += 1 << len(events)
        trial = shift((min(cash), max(cash)), size)
        checks["exact"] += 1
        checks["exact_cash"] += len(cash)
        if prior is not None:
            require(prior[0] <= trial[0] <= trial[1] <= prior[1], "Exact cash escaped original range")

    try:
        boxes = shift(cover.propagation(p, held, initial, events, work.boxes), size)
    except exact.Missing as problem:
        checks["cover_" + str(problem)] += 1
        boxes = None

    if trial is not None:
        if boxes is not None:
            require(boxes[0] <= trial[0] <= trial[1] <= boxes[1], "Exact cash escaped reserve boxes")
            checks["compared_exact"] += 1
            checks["compared_cash"] += len(cash)
            checks["same_extrema"] += int(trial == boxes)
        return trial
    if status in BUDGET and boxes is not None:
        checks["complete_cover_after_limits"] += 1
        return interval.intersect(prior if prior is not None else (None, None), boxes)
    checks["kept_original"] += 1
    return prior


def replay(p, entry, held, size, orders, work):
    """Use the original per-rank semantics, then improve geometric enclosures alone."""
    previous, why = old.replay(p, entry, held, size, orders, Counter(checked=256))
    if why != "bounded" and why not in GEOMETRY:
        return previous, previous
    start, suffix = prefix(p, held, entry, orders)
    improved = prove(p, held, start, suffix, size, previous, work)
    work.checks["range_change"] += int(improved != previous)
    work.checks["rank_recovered"] += int(previous is None and improved is not None)
    return previous, improved


def hull(parts, cell):
    require(len(parts) + cell.misses == cell.ranks, "Uncounted rank or duplicate refusal")
    opened = parts.count(None)
    if opened:
        return cell._replace(status="unknown", open_ranks=opened, low=None, high=None)
    if not parts:
        require(cell.status == "miss", "Changed rejection count")
        return cell
    if cell.misses:
        parts.append((0, 0))
    low, high = exact.enclose(parts)
    status = "strict" if cell.status == "strict" else "bounded"
    return cell._replace(status=status, open_ranks=0, low=low, high=high)


def amount(path, size, cells, checks):
    """The +5% traversal is the frozen anchor order. Remaining ranks affect only +10%."""
    if all(c.status not in ("bounded", "unknown") for c in cells):
        return cells
    entries, exits = path.indices(rb.ENTRY), path.indices(rb.EXIT)
    pairs = len(entries) * len(exits)
    require(pairs == cells[0].ranks, "Wrong rank count")
    if pairs > rb.MAX_PAIRS or pairs * max(1, len(path.ages)) > rb.MAX_STEPS:
        return cells
    work = Work(checks)
    active = []
    results = []
    for i in entries:
        held, state = (
            transact(path.p, path.states[i], True, size) if i < len(path.states) else (None, None)
        )
        if held is None:
            results.extend([(0, None, None)] * len(exits))
            continue
        band = next((k for k, q in enumerate(cells) if held >= q.min_out), len(g.CAPS))
        if band < len(g.CAPS):
            active.append((band, i, held, state))
    for band, i, held, state in sorted(active, key=lambda a: a[0] > 1):
        for j in exits:
            require(i <= j, "Misordered rank")
            a, b = (
                (None, None)
                if j >= len(path.states)
                else replay(path.p, state, held, size, path.calls[i:j], work)
            )
            results.append((band, a, b))
    work.close()
    changed = []
    for k, cell in enumerate(cells):
        original = hull([a for band, a, _ in results if band <= k], cell)
        require(original == cell, "Per-rank reconstruction differs from original grid")
        changed.append(hull([b for band, _, b in results if band <= k], cell))
    return tuple(changed)


def validate(previous, changed):
    g.check_row(previous)
    g.check_row(changed)
    for a, b in zip(previous, changed, strict=True):
        if a == b:
            continue
        require(a[1:6] == b[1:6] and a.open_ranks >= b.open_ranks, "Changed price or order count")
        if a.status == "unknown":
            require(
                b.status in ("unknown", "bounded") and a.open_ranks > b.open_ranks,
                "Unknown outcome changed without a rank proof",
            )
        else:
            require(
                a.status == b.status == "bounded" and a.low <= b.low <= b.high <= a.high,
                "Changed exact result, admission or widened interval",
            )


def one(path, *, reference=None, checks=None):
    """Reprice a verified Path or FreshPath. Inputs are never read from a network or a calendar."""
    if checks is None:
        checks = {s: Counter() for s in g.SIZES}
    previous = old.one(path, {s: Counter(checked=256) for s in g.SIZES})
    if reference is not None:
        require(previous == tuple(reference), "Input path does not match the baseline row")
    revised = tuple(
        q
        for i, size in enumerate(g.SIZES)
        for q in amount(path, size, previous[3 * i : 3 * i + 3], checks[size])
    )
    validate(previous, revised)
    return revised
