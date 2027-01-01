"""One-sided feasibility checks for pre-migration TON price forecasts.

These checks do not expose order placement, change model scores or assume
the nominal fundraising target is the actual token migration condition.
See data/ton_ml/price_limits/README.md for the integer rounding proof.
"""

from __future__ import annotations

import argparse
from math import gcd

from . import scenario_curve as c
from .core import END, HOME, TON, encode, read, require, utc
from .mark_plan import ORDERS

OUT = HOME / "price_limits"
PLAN_SHA = "17f9b19db646849bb1e7b3abe635c3f354f0b11c7bccf450a0967373ef449296"
SUMMARY_SHA = "4b8b98b3b781eaf66e1865412e67befd3864868d475c6b72666555762b3d617d"
MAX_TRADES = 1_000_000_000
CHECK_BUDGETS = (1_000_000, MAX_TRADES)
MAX_COINS = (1 << 120) - 1
LEVELS = (5, 20, 50, 100, 300, 1000)
STAKES = (100_000_000, 500_000_000, TON, 2 * TON, 5 * TON, 10 * TON, 25 * TON)
CAP_BPS = (200, 500, 1000)


def _ratio(num, den):
    require(
        type(num) is type(den) is int and min(num, den) > 0,
        "Use a positive integer ratio",
    )
    g = gcd(num, den)
    return num // g, den // g


def _bounds(parameters, supply, raised, graduated, max_trades):
    p = c._params(parameters, None)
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


def limit(prefix, *, max_trades=MAX_TRADES):
    """Conditional upper ratio for a validated minute. No later state is accepted."""
    from .market import market_inputs

    market_inputs(prefix)
    last = prefix["events"][-1] if prefix["events"] else {}
    return _bounds(
        prefix["launch"]["parameters"],
        last.get("circulating_supply_raw", 0),
        last.get("raised_funds_nanoton", 0),
        last.get("graduated", False),
        max_trades,
    )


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


def exceeds(cap, num, den=1):
    """True excludes this price conditional on the budget. False does not promise a hit."""
    n, d = _ratio(num, den)
    if cap["status"] != "bounded":
        return None
    return n * cap["max_ratio_den"] > d * cap["max_ratio_num"]


def entry_floor(cap, size_nanoton):
    """Lower ratio for gross effective buy price at +65 relative to spot at +60.

    A sale cannot lower K, so for any later state x' <= alpha,
    y' >= ceil(K / alpha). Ignore positive supply to maximize units bought.
    This bound needs no finite trade count. It applies to ordinary buy quotes
    including the base fee, excluding fixed overhead and optional affiliates.
    """
    c._check_size(size_nanoton, 0)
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


def _scenario_entry(row, size):
    """Independent round-trip check against the agreed +65 quote definition."""
    if row["reason_before"] or not c.eligible(row, size):
        return None
    p = row["parameters"]
    units, _, reason = c._buy(p, row["s65"], row["r65"], size)
    if reason:
        return None
    return size * (p["alpha"] - row["s60"]), units * (p["beta"] + row["r60"])


def _screen(pairs):
    upper = {str(n): {str(k): 0 for k in LEVELS} for n in CHECK_BUDGETS}
    lower = {str(s): {str(bp): 0 for bp in CAP_BPS} for s in STAKES}
    offered = {str(s): 0 for s in STAKES}
    checkable = {str(s): 0 for s in STAKES}
    upper_checks = 0
    storage_only = {str(k): 0 for k in LEVELS}
    no_rounding = {str(k): 0 for k in LEVELS}
    for r, h in pairs:
        require(
            h["jetton"] == r["jetton"] and h["t0"] == r["t0"] and h["points"] > 0,
            "Unexpected state or unavailable entry",
        )
        for budget in CHECK_BUDGETS:
            result = limit_row(r, max_trades=budget)
            require(result["status"] == "bounded", "No valid budget bound")
            require(
                not exceeds(result, h["max_num"], h["max_den"]),
                "An observed peak exceeded the bound",
            )
            upper_checks += 1
            for pct in LEVELS:
                upper[str(budget)][str(pct)] += int(exceeds(result, 100 + pct, 100))
        p = r["parameters"]
        m = p["alpha"] - p["on_sell_supply"]
        x = p["alpha"] - r["s60"]
        for pct in LEVELS:
            no_rounding[str(pct)] += int((100 + pct) * m * m > 100 * x * x)
            storage_only[str(pct)] += int(
                (100 + pct) * result["storage_max_ratio_den"]
                > 100 * result["storage_max_ratio_num"]
            )
        for size in STAKES:
            if not c.eligible(r, size):
                continue
            floor = entry_floor(result, size)
            require(floor["status"] == "bounded", "Unsupported offered amount")
            offered[str(size)] += 1
            quote = _scenario_entry(r, size)
            if quote is not None:
                checkable[str(size)] += 1
                require(
                    not below(floor, *quote),
                    "Observed hypothetical entry price below lower limit",
                )
            for bp in CAP_BPS:
                lower[str(size)][str(bp)] += int(below(floor, 10_000 + bp, 10_000))
    return {
        "launches": len(pairs),
        "upper_by_budget": upper,
        "upper_no_rounding_for_comparison": no_rounding,
        "upper_storage_only": storage_only,
        "entry_caps_excluded": lower,
        "eligible_for_stake": offered,
        "known_entry_quotes": checkable,
        "peak_checks": upper_checks,
        "entry_checks": sum(checkable.values()),
    }


def report():
    """Only historic, already opened Uranus v3.1 support. Never read weights or forecasts."""
    from . import scenario_path as path

    spec = read(OUT / "plan.json", PLAN_SHA)
    require(
        spec["curve_tape"] == c.TAPE_SHA
        and spec["path_tape"] == path.PATH_SHA
        and tuple(spec["max_trades"]) == CHECK_BUDGETS
        and tuple(spec["sizes_nanoton"]) == STAKES
        and tuple(spec["price_percent"]) == LEVELS
        and tuple(spec["cap_bps"]) == CAP_BPS,
        "Different feasibility study",
    )
    periods = [(utc(day), utc(end)) for _, day, end in ORDERS]
    base = []
    valid = []
    for state, history in zip(c.rows(), path.rows(), strict=True):
        if not c.eligible(state, 100_000_000):
            continue
        base.append((state, history))
        if state["split"] != "development" or any(
            t <= state["t0"] and state["t0"] + END <= u for t, u in periods
        ):
            valid.append((state, history))
    require(
        len(base) == 14315 and len(valid) == 9886, "Different temporal validation set"
    )
    return {
        "schema": spec["schema"],
        "plan": PLAN_SHA,
        "eligible": _screen(base),
        "validation": _screen(valid),
    }


def verify():
    expected = read(OUT / "summary.json", SUMMARY_SHA)
    observed = report()
    require(encode(expected) == encode(observed), "Feasibility counts differ")
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="also show full development population"
    )
    args = parser.parse_args()
    result = verify()
    print(
        encode(result if args.json else result["validation"], pretty=True).decode(),
        end="",
    )


if __name__ == "__main__":
    main()
