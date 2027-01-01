"""Preserve all known ranks and conditional order responses at each fixed exit time."""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections import Counter

from . import payout_grid as payout
from . import payout_grid_engine as conditional
from . import response_bounds as rb
from . import response_grid as grid
from . import response_grid_replay as prior
from . import response_refine_grid as refined
from . import response_refine_grid_engine as engine
from .core import TON, encode, require
from .rb_fresh_engine import FreshPath

EXITS = (95, 125, 185, 245)
PRIMARY = 125
ANCHOR = refined.ANCHOR


class Window:
    """Adapt only the reserved exit clock, including the final second and no later requests."""

    def __init__(self, path, expiry):
        require(expiry in EXITS and type(expiry) is int, "Unregistered exit time")
        self.signal = {
            k: path.signal[k]
            for k in ("parameters", "graduated_60s", "s60", "r60", "s65", "r65", "reason_before")
        }
        self.p = path.p
        self.expiry = expiry
        n = bisect_right(path.ages, expiry)
        self.ages = path.ages[:n]
        self.calls = path.calls[:n]
        self.states = path.states[: n + 1]
        require(
            len(self.states) == len(self.calls) + 1 and len(self.calls) <= len(self.ages),
            "Verified suffix mistaken for an ordinary request",
        )

    def indices(self, t):
        require(t in (rb.ENTRY, rb.EXIT), "Unknown rank clock")
        age = self.expiry if t == rb.EXIT else rb.ENTRY
        return range(bisect_left(self.ages, age), bisect_right(self.ages, age) + 1)


def ceiling(state):
    """Generous ordinary-sale ceiling before future messages. No sale/migration assumption for open ranks."""
    p = state["parameters"]
    if not grid.surface.j.o.c.eligible(state, TON):
        return None
    alpha, beta = p["alpha"], p["beta"]
    initial = (alpha - state["s60"]) * (beta + state["r60"])
    minimum_v = (initial + alpha - 1) // alpha
    fee = 10000 + p["base_fee_bps"]
    credit = TON * 10000 // fee
    largest_units = min(p["on_sell_supply"] - 1, alpha * credit // (minimum_v + credit))
    require(minimum_v >= beta and largest_units > 0, "Invalid decision or ordinary upper bound")
    x = alpha - p["on_sell_supply"] + 1
    y = beta + p["raising_funds"] - 1
    gross = min(p["raising_funds"] - 1, y * largest_units // (x + largest_units))
    return gross * 10000 // fee - TON - grid.COST


def ordinary(window, stats):
    """Exactly the frozen, amount-specific three-price arithmetic, keeping the +5% case."""
    before = prior.amount(window, TON, Counter(checked=256))
    after = engine.amount(window, TON, before, stats)
    for old, new in zip(before, after, strict=True):
        grid.validate(new, TON)
        if old.status in ("unavailable", "strict", "miss"):
            require(old == new, "Earlier exact result altered")
        elif old.status == "bounded":
            require(
                new.status == "bounded" and old.low <= new.low <= new.high <= old.high,
                "Earlier bounds widened",
            )
    return after


def sensitivity(known, expiry, prior_cells, claims, stats):
    """Do not resolve ambiguities at a payment sharing the exact exit second."""
    original = prior_cells[1]
    if known is None or original.status != "unknown":
        return original
    relevant = [event for event in claims if event["age"] <= expiry]
    if not relevant:
        return original
    if any(v["age"] == expiry for v in relevant):
        stats["tied_payment_preserved"] += 1
        return original
    path = Window(known, expiry)
    require(
        len(path.indices(rb.ENTRY)) * len(path.indices(rb.EXIT)) == original.ranks,
        "Conditional operation changed the set of ranks",
    )
    after = [event for event in relevant if event["age"] > rb.ENTRY]
    if after:
        first = after[0]["lt"]
        result = conditional.quote(path, TON, prior_cells, first, stats)[1]
        require(result.status != "strict", "Later payout credited an exact execution")
        group = "after"
    else:
        result = ordinary(path, stats)[1]
        group = "pre"
    grid.validate(result, TON)
    require(
        original[1:5] == result[1:5]
        and original.misses <= result.misses
        and result.open_ranks <= original.open_ranks,
        "New entry or broader uncertainty under alternate settlement",
    )
    stats[group + "_processed"] += 1
    stats[group + "_resolved"] += int(result.status != "unknown")
    return result


def line(path, known, claims, checks):
    """One position and one full exit in each alternative clock. Positions never move between clocks."""
    entries = len(path.indices(rb.ENTRY))
    max_nt = ceiling(path.signal)
    conventional = []
    scenarios = []
    for expiry in EXITS:
        view = Window(path, expiry)
        unmodified = ordinary(view, checks["ordinary"][expiry])
        baseline = unmodified[1]
        alternative = sensitivity(known, expiry, unmodified, claims, checks["payout"][expiry])
        require(
            len(view.indices(rb.ENTRY)) == entries
            and baseline.ranks == entries * len(view.indices(rb.EXIT)),
            "Altered entry ranks",
        )
        conventional.append(baseline)
        scenarios.append(alternative)
    return entries, max_nt, tuple(conventional), tuple(scenarios)


def compute(*, progress=False):
    """Read the fixed historical projections only, with full +245 release parity checks."""
    raw = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    states = grid.surface.j.o.c.rows()
    verified = payout.chosen()
    checks = {k: {expiry: Counter() for expiry in EXITS} for k in ("ordinary", "payout")}
    body = {k: bytearray() for k in checks}
    for i, (signal, line_raw, (asset, t, original), (a, t0, adjusted)) in enumerate(
        zip(states, raw.splitlines(), refined.rows(), payout.rows(), strict=True)
    ):
        require(
            (signal["jetton"], signal["t0"]) == (asset, t) == (a, t0) and rb.allowed(t),
            "Mismatched activation or invalid cutoff",
        )
        path = FreshPath(json.loads(line_raw), signal)
        case = verified.pop(i, None)
        known = FreshPath((a, case["records"], [], None), signal) if case is not None else None
        claims = case["claims"] if case is not None else []
        try:
            ranks, maximum, left, right = line(path, known, claims, checks)
            require(
                left[-1] == original[ANCHOR] and right[-1] == adjusted[ANCHOR],
                "Reference +245 results changed",
            )
        except ValueError as exc:
            raise ValueError(f"Unmatched exit clock on archive activation {i}") from exc
        for tag, values in (("ordinary", left), ("payout", right)):
            body[tag].extend(encode((asset, t, ranks, maximum, values)))
        if progress and (i + 1) % 2000 == 0:
            print("Validated all clocks", i + 1, flush=True)
    require(i + 1 == grid.N and not verified, "Truncated evidence")
    return {k: bytes(v) for k, v in body.items()}, {
        t: {str(k): dict(c) for k, c in vals.items()} for t, vals in checks.items()
    }
