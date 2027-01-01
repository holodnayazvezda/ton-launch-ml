from __future__ import annotations

from math import gcd

from model.engine.common.artifacts import require
from model.engine.pricing import scenarios as scenario_curve

MAX_TRADES = 1_000_000_000
MAX_COINS = (1 << 120) - 1


def _ratio(num, den):
    require(
        type(num) is type(den) is int and min(num, den) > 0,
        "Use a positive integer ratio",
    )
    g = gcd(num, den)
    return num // g, den // g


def _bounds(parameters, supply, raised, graduated, max_trades):
    p = scenario_curve._params(parameters, None)
    a, b = p["alpha"], p["beta"]
    m = a - p["on_sell_supply"]
    require(
        type(max_trades) is int and max_trades >= 0,
        "Nonnegative integer trade budget required",
    )
    require(
        type(supply) is type(raised) is int
        and min(supply, raised) >= 0
        and supply <= p["on_sell_supply"]
        and type(graduated) is bool,
        "Unsupported circulating supply or clock",
    )
    out = {
        "status": "unavailable",
        "max_ratio_num": None,
        "max_ratio_den": None,
        "max_trades": max_trades,
        "basis": "unsupported_coin_range",
        "storage_max_ratio_num": None,
        "storage_max_ratio_den": None,
    }
    if graduated:
        return {**out, "status": "already_migrated", "basis": "no_active_curve"}
    if max(a, b, raised, p["raising_funds"]) > MAX_COINS:
        return out
    x, y = a - supply, b + raised
    product = x * y
    absolute_num, absolute_den = _ratio((b + MAX_COINS) * x, m * y)
    out.update(
        storage_max_ratio_num=absolute_num,
        storage_max_ratio_den=absolute_den,
        decision_x=x,
        decision_y=y,
        parameters=p,
    )
    # A sale adds less than x' <= alpha to K. At a buy K>(x'-1)*y'.
    # K <= alpha*(m-1) implies y' <= alpha, hence the same rounding bound.
    upper = product + max_trades * (a - 1)
    if m <= 1 or upper > a * (m - 1):
        out["basis"] = "rounding_budget_condition_failed"
        return out
    # Spot / decision_spot <= (upper/m^2) / (y/x).
    n, d = _ratio(upper * x, m * m * y)
    if absolute_num * d < n * absolute_den:
        n, d = absolute_num, absolute_den
    out.update(
        status="bounded",
        basis="ordinary_curve_with_trade_count_budget",
        max_ratio_num=n,
        max_ratio_den=d,
    )
    return out


def limit_row(row, *, max_trades=MAX_TRADES):
    """Same calculation from historical states, reading only first-minute fields."""
    require(
        type(row["graduated_60s"]) in (int, bool) and row["graduated_60s"] in (0, 1),
        "Invalid migration flag",
    )
    return _bounds(
        row["parameters"],
        row["s60"],
        row["r60"],
        bool(row["graduated_60s"]),
        max_trades,
    )


def entry_floor(cap, size_nanoton):
    """Lower ratio for gross effective buy price at +65 relative to spot at +60.

    A sale cannot lower K, so for any later state x' <= alpha,
    y' >= ceil(K / alpha). Ignore positive supply to maximize units bought.
    This bound needs no finite trade count. It applies to ordinary buy quotes
    including the base fee, excluding fixed overhead and optional affiliates.
    """
    scenario_curve._check_size(size_nanoton, 0)
    out = {
        "status": "unavailable",
        "min_ratio_num": None,
        "min_ratio_den": None,
        "max_units_raw": None,
        "size_nanoton": size_nanoton,
        "basis": "no_active_curve",
    }
    if cap["status"] == "already_migrated":
        out["status"] = "already_migrated"
        return out
    if "parameters" not in cap:
        return out
    p = cap["parameters"]
    x, y, a = cap["decision_x"], cap["decision_y"], p["alpha"]
    credit = size_nanoton * 10_000 // (10_000 + p["base_fee_bps"])
    min_y = max(p["beta"], (x * y + a - 1) // a)
    units = min(p["on_sell_supply"] - 1, a * credit // (min_y + credit))
    if units <= 0 or min_y - p["beta"] + credit >= p["raising_funds"]:
        return {**out, "basis": "no_supported_ordinary_buy", "max_units_raw": 0}
    n, d = _ratio(size_nanoton * x, units * y)
    out.update(
        status="bounded",
        basis="effective_buy_base_fee_before_fixed_overhead",
        min_ratio_num=n,
        min_ratio_den=d,
        max_units_raw=units,
    )
    return out


def below(floor, num, den=1):
    """True if a proposed entry-price cap is strictly below even the cheapest quote."""
    n, d = _ratio(num, den)
    if floor["status"] != "bounded":
        return None
    return n * floor["min_ratio_den"] < d * floor["min_ratio_num"]
