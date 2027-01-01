"""Stake-specific sensitivity of the fixed +80 reserve and cash estimates."""

from __future__ import annotations

import math

from model.engine.common.artifacts import require
from model.engine.late import buyer_mix as route_core
from model.engine.late import outcomes as grid
from model.engine.late import probabilities as partition


def levels(state):
    require(
        state is not None and state.base_fee_bps == 300 and not state.graduated,
        "Not an active 3% curve",
    )
    limits = []
    for stake in partition.SIZES:
        price = grid.cost(state, stake)
        amount = price.get("break_even_nt") if price else None
        if amount is None:
            limits.append(None)
            continue
        h = amount * 100 // 103
        require(0 < h and (amount - 1) * 100 // 103 < h, "Incorrect credit threshold")
        limits.append(h)
    return limits


def solve(op, ratios, depth, weights, tape):
    """Reuse the 1 TON conditional conversion rate and transfer reserve survival.

    ratios contains only in-sample, already matured net flows and the matching
    1 TON thresholds. The query supplies its time-80 state, never its future.
    """
    require(
        len(weights) == len(ratios) == 847
        and len(depth) == 4
        and all(k is None or (type(k) is int and k > 0) for k in depth),
        "Unknown hurdle population",
    )
    require(all(0 <= s < 80 and c in (0, 1, 2) for s, c in tape), "Future operation")
    raw = route_core.infer(op, weights, tape)
    e, c = raw["external"], raw["creator_only"]
    _, cn, cy, en, ey = op["classes"]
    external = en + ey
    creator = cn + cy
    a = math.fsum(weights[i] for i in external)
    b = math.fsum(weights[i] for i in creator)
    lo, hi = op["conversion"][2]
    base = depth[2]
    out = {}
    for stake, h in zip(partition.SIZES, depth, strict=True):
        k = str(stake)
        supported = h is not None and base is not None
        parent = raw["by_nanoton"][k]
        q = raw["p_sufficient_1ton"]
        if supported:

            def crossed(i, threshold=h):
                increment, minimum = ratios[i]
                return minimum * threshold <= increment * base

            qe = math.fsum(weights[i] for i in external if crossed(i)) / a
            qc = math.fsum(weights[i] for i in creator if crossed(i)) / b
            q = e * qe + c * qc
            p = lo + (hi - lo) * q
            if stake == 10**9:
                require(
                    abs(p - parent) < 1e-12
                    and abs(q - raw["p_sufficient_1ton"]) < 1e-12,
                    "1 TON estimate moved",
                )
                p = parent
                q = raw["p_sufficient_1ton"]
        else:
            p = parent
        require(0 <= p <= 1 and 0 <= q <= 1, "Invalid transferred probability")
        out[k] = {
            "supported": supported,
            "required_credit_nt": h,
            "p_flow": q,
            "p_positive": p,
            "parent_flow": raw["p_sufficient_1ton"],
            "parent_positive": parent,
        }
    return out
