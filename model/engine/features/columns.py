from __future__ import annotations

from model.engine.pricing.fees import COST

# Historical feature grid; it differs from the four live stakes.
SIZES = (100_000_000, 250_000_000, 500_000_000, 1_000_000_000)

LEVELS = (0, 20, 50, 100, 300)
COLUMNS = (
    "buy_ton",
    "sell_ton",
    "buyers",
    "sellers",
    "late_buy_ton",
    "late_sell_ton",
    "new_buyers_half2",
    "idle_buy_seconds",
    "active_seconds",
    "largest_share",
    "buy_hhi",
    "buyer_retention",
    "requester_sales_ton",
    "other_inflow_ton",
    "initial_ton",
    "fraction_sold",
    "reserve_momentum",
    "last_15_return",
    "off_peak",
    "churn",
)
