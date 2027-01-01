"""Transfer features in units of curve cash movement. Never used to price outcomes."""

from __future__ import annotations

import math
from pathlib import Path

from .core import HOME, ROOT, TON, digest, read, require
from .mark_plan import COST, STAKE
from .mark_runtime import CURRENT, TABLES, load_model, quote
from .market import market_inputs
from .score import predict_head

FOLDER = HOME / "barrier"
PUBLICATION = FOLDER / "release"
PLAN = "89e64bcaabe23c351a75209014e90b06a78f213fd4bfa681a9232b6b1a73f424"
RELATIVE = (
    "buyers",
    "sellers",
    "buys",
    "sells",
    "new_buyers_half2",
    "buyers_half2",
    "active_seconds",
    "idle_seconds",
    "idle_buy_seconds",
    "first_trade_delay",
    "largest_share",
    "buy_hhi",
    "largest_late_fraction",
    "matched_in_minute",
    "buyer_retention",
    "requester_share",
    "negative_inventory",
    "requester_gone",
    "simultaneous_share",
    "first_block_fraction",
    "dual_side",
    "largest_position",
    "late_fraction",
    "no_entry",
    "possible_on_curve",
    "fraction_raised",
    "fraction_sold",
    "imbalance",
    "off_peak",
    "churn",
    "realized_volatility",
    "last_15_return",
    "last_30_return",
    "log_price_range",
    "reserve_momentum",
)
FLOWS = (
    "buy_ton",
    "late_buy_ton",
    "other_inflow_ton",
    "late_fresh_spend_ton",
    "late_return_spend_ton",
    "sell_ton",
    "late_sell_ton",
    "requester_sales_ton",
    "net_ton",
    "late_net_ton",
    "max_buyer_ton",
    "first_second_buy_ton",
    "initial_ton",
    "last_10_buy",
    "last_10_sell",
    "median_size_ton",
)
ECONOMIC = (
    "cost_fraction",
    "floor_drop",
    "raise_over_up",
    "room_over_up",
    "raise_over_down",
    "largest_over_down",
    "requester_over_down",
    "buyers_over_down",
    "late_over_down",
    "exit_capacity",
    "base_loss20",
    "downside_access",
    "fee_adjusted_down_margin",
)
COLS = RELATIVE + tuple("up_" + k for k in FLOWS) + ECONOMIC


def market_key(x):
    # Used for coverage reporting only. Round-off below a microTON does not form a new class.
    beta = x["reserve_ton"] - x["raised_ton"]
    return f"{int(x['base_fee_bps'])}/{round(beta * 1_000_000)}"


def movement(reserve, fee_bps, pnl):
    """Continuous TON reserve move necessary for the specified net/stake target.

    Approximate other traders' final reserve product by its initial value.
    If r is the reserve at entry, z at exit (excluding us), c our net
    contribution and f=1+fee, proceeds/stake = z(z+c)/(r(r+c) f^2).
    The signed root is a dimensioned feature. Integer transaction replay
    with observed supply still determines the label.
    """
    require(reserve > 0 and 0 <= fee_bps < 10000 and pnl > -1, "Invalid movement parameters")
    f = 1 + fee_bps / 10000
    credit = STAKE / TON / f
    target = (1 + COST / STAKE + pnl) * f * f
    return math.sqrt((credit / 2) ** 2 + target * reserve * (reserve + credit)) - credit / 2 - reserve


def relative(x):
    r, a = float(x["reserve_ton"]), float(x["raised_ton"])
    fee = float(x["base_fee_bps"])
    require(r > a >= 0 and 0 <= fee < 10000, "Invalid virtual reserve")
    up = movement(r, fee, 0.0)
    down = -movement(r, fee, -0.2)
    require(up > 0, "Inconsistent cost threshold")
    # When fees alone consume 20%, the drawdown barrier is already crossed.
    # Avoid singular ratios by using the break-even move as the fallback scale.
    scale = down if down > 0 else up
    fee_factor = 1 + fee / 10000
    c = STAKE / TON / fee_factor
    beta = r - a
    floor_drop = 1 + COST / STAKE - beta * (beta + c) / (r * (r + c) * fee_factor**2)

    def ratio(value, denominator):
        return max(-50.0, min(50.0, value / denominator))

    values = {k: float(x[k]) for k in RELATIVE}
    values.update({"up_" + k: ratio(float(x[k]), up) for k in FLOWS})
    # Fraction of the current supply times its marginal capitalization.
    # In a constant-product pool the sell drains r*d/(r+d), where
    # d is the pre-fee marginal valuation. The fraction uses trade deltas.
    d = x["largest_position"] * x["curve_cap_ton"]
    largest = r * d / (r + d)
    values.update(
        cost_fraction=1 + COST / STAKE - 1 / fee_factor**2,
        floor_drop=floor_drop,
        raise_over_up=ratio(a, up),
        room_over_up=ratio(x["margin_to_graduation"], up),
        raise_over_down=ratio(a, scale),
        largest_over_down=ratio(largest, scale),
        requester_over_down=ratio(x["creator_exit_risk"] * x["required_credit_ton"], scale),
        buyers_over_down=ratio(x["buy_ton"], scale),
        late_over_down=ratio(x["late_net_ton"], scale),
        exit_capacity=ratio(a - largest, scale),
        base_loss20=float(down <= 0),
        downside_access=float(a >= down),
        fee_adjusted_down_margin=ratio(a - down, up),
    )
    require(tuple(values) == COLS and all(map(math.isfinite, values.values())), "Bad relative features")
    return values


def probabilities(bundle, raw, activity):
    row = relative(raw)

    def joint(which):
        return sum(predict_head(head, row) for head in bundle[which]) / len(bundle[which])

    p = min(activity, joint("win"))
    loss = min(1 - p, joint("risk"))
    return dict(p_positive_mark=p, p_loss20_or_unavailable=loss)


def load_extra(folder=PUBLICATION):
    folder = Path(folder)
    receipt = read(folder / "fit.json")
    require(receipt["plan_sha256"] == digest(FOLDER / "plan.json") == PLAN, "Wrong barrier plan")
    require(
        receipt["code_sha256"]
        == {k: digest(ROOT / "tonml" / k) for k in ("barriers.py", "barrier_fit.py")},
        "Relative model source changed",
    )
    require(
        receipt["tables_sha256"] == digest(TABLES / "index.json")
        and receipt["selection_sha256"] == digest(folder / "selection.json"),
        "Modified relative inputs",
    )
    model = read(folder / "model.json", receipt["model_sha256"])
    main, sha = load_model(CURRENT)
    require(
        model["primary_sha256"] == sha
        and model["fit_n"] == main["fit_n"]
        and model["calibration_n"] == main["calibration_n"]
        and model["valid_from"] == main["valid_from"],
        "Incompatible relative model",
    )
    return (main, sha), model, receipt["model_sha256"]


def diagnostic(prefix, original, extra, sha):
    result = quote(prefix, *original)
    x = market_inputs(prefix)
    regime = market_key(x)
    trained = extra["seen"].get(regime, 0)
    alternative = None if result["p_activity"] is None else probabilities(extra, x, result["p_activity"])
    result.update(
        fee_bps=x["base_fee_bps"],
        virtual_ton_at_genesis=x["reserve_ton"] - x["raised_ton"],
        same_fee_and_virtual_ton_in_fit=trained,
        coverage="unseen_in_fit" if not trained else "seen_in_fit",
        relative_comparison=alternative,
        relative_model_sha256=sha,
        status_source="original_quote_v2",
    )
    return result
