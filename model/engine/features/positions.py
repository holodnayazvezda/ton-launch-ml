from __future__ import annotations

from model.engine.common.artifacts import require
from model.engine.pricing import limits as price_limits
from model.engine.pricing import scenarios as scenario_curve


def state(prefix):
    """Use the last verified event. Field names retain the fitted 60-slot schema."""
    last = prefix["events"][-1] if prefix["events"] else {}
    return {
        "parameters": prefix["launch"]["parameters"],
        "r60": last.get("raised_funds_nanoton", 0),
        "s60": last.get("circulating_supply_raw", 0),
        "graduated_60s": int(bool(last.get("graduated", False))),
    }


def units(p, reserves, credit):
    """Integer ordinary buy, rejecting the reserved post-migration region."""
    if reserves is None:
        return 0
    x, y = reserves
    result = x * credit // (y + credit)
    if (
        x - result <= p["alpha"] - p["on_sell_supply"]
        or y - p["beta"] + credit >= p["raising_funds"]
    ):
        return 0
    return result


def context(s, size, caps):
    """Compare each price cap with the marginal price at the observed boundary."""
    p = s["parameters"]
    x, y = p["alpha"] - s["s60"], p["beta"] + s["r60"]
    offered = scenario_curve.eligible(s, size)
    floor = price_limits.entry_floor(price_limits.limit_row(s), size)
    credit = size * 10000 // (10000 + p["base_fee_bps"])
    now = units(p, (x, y), credit) if offered else 0
    out = []
    for num, den in caps:
        blocked = price_limits.below(floor, num, den)
        needed = (size * x * den + num * y - 1) // (num * y)
        now_yes = now >= needed
        require(not now_yes or not blocked, "Quote below the physical floor")
        out.append((needed, now_yes, blocked))
    return offered, x, y, credit, out
