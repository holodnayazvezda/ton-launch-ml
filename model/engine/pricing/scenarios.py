from __future__ import annotations

from model.engine.common.artifacts import TON, require

MIN_SIZE, MAX_SIZE = 10_000_000, 25 * TON
BPS = 10_000
PARAMS = ("alpha", "beta", "on_sell_supply", "raising_funds", "base_fee_bps")


def _uint(v, minimum=0):
    return type(v) is int and v >= minimum


def _check_size(size, cost):
    require(
        type(size) is int and MIN_SIZE <= size <= MAX_SIZE and _uint(cost),
        "Use 0.01 to 25 TON in integer nanoton and nonnegative integer overhead",
    )


def _params(p, max_supply_raw):
    require(
        isinstance(p, dict)
        and all(_uint(p.get(k), 1) for k in PARAMS[:-1])
        and p["alpha"] > p["on_sell_supply"]
        and _uint(p.get("base_fee_bps"))
        and p["base_fee_bps"] < BPS,
        "Bad curve parameters",
    )
    require(
        max_supply_raw is None or _uint(max_supply_raw, p["on_sell_supply"]),
        "Issued allocation exceeds supplied total",
    )
    return {k: p[k] for k in PARAMS}


def _reserved(p, s, r):
    return s >= p["on_sell_supply"] or r >= p["raising_funds"]


def _buy(p, s, r, stake):
    credit = stake * BPS // (BPS + p["base_fee_bps"])
    units = (p["alpha"] - s) * credit // (p["beta"] + r + credit)
    if units <= 0:
        return None, None, "entry_rounds_to_zero"
    if _reserved(p, s + units, r + credit):
        return None, None, "entry_reaches_reserved_region"
    return units, credit, None


def eligible(row, size_nanoton):
    """Uses the decision state only, without invoking future event tests."""
    _check_size(size_nanoton, 0)
    return (
        not row["graduated_60s"]
        and _buy(row["parameters"], row["s60"], row["r60"], size_nanoton)[2] is None
    )
