from __future__ import annotations

import math
from bisect import bisect_left, bisect_right

from model.engine.baseline import payouts as release
from model.engine.common.artifacts import read, require
from model.engine.common.identifiers import HOME
from model.engine.early import bounds as support_bound
from model.engine.early import distribution as cash_curve

METHOD = "27ad0d66954b133adfbb28748608e3829f7dc37d6c876751b3d025903aaeaaa5"


def precompute(bundle):
    # Sort order and multiplicities are the same as the closed cash release.
    out = {}
    for table in bundle[1].values():
        bottom = -table.size - cash_curve.COST
        for block in table.blocks.values():
            # A write-off is always at bottom. A confirmed zero payment
            # would collide with it and make the shortcut in project invalid.
            require(
                bisect_right(block.amounts, bottom) / block.n == block.unknown,
                "Ambiguous bottom payout",
            )
            total = 0
            values = [0]
            for a in block.amounts:
                total += a
                values.append(total)
            out[block] = tuple(values)
    return out, read(HOME / "support/protocol.json", METHOD)["time_ns"]


def project(distribution, base, limit, sums):
    size = distribution.size
    low = -size - cash_curve.COST
    require(
        low < limit <= -cash_curve.MISS and base["stake_nanoton"] == size,
        "Payout interval",
    )
    shift = []
    gaps = []
    for block, weight in distribution.blocks:
        left = bisect_right(block.amounts, low)
        right = bisect_left(block.amounts, limit)
        gap = right - left
        if gap:
            rate = weight / block.n
            volume = sums[block][right] - sums[block][left]
            gaps.append(rate * gap)
            shift.append(rate * ((gap * limit - volume) / (limit - low)))
    gap = math.fsum(gaps)
    bottom = distribution.unknown + math.fsum(shift)
    require(
        0 <= bottom <= 1 + 1e-12 and bottom <= distribution.unknown + gap + 1e-12,
        "Incorrect mass",
    )
    bottom = min(1.0, bottom)
    p = bottom if 5 * limit > -size else base["p_loss20"]
    # On a gap the only change in cumulative probability is the flat section.
    q = []
    for rank, value in zip((0.1, 0.5, 0.9), base["quantiles_nanoton"], strict=True):
        q.append(low if rank <= bottom else max(limit, value))
    goal = size * base["net_target_bps"] // 10000
    reach = 1 - bottom if low < goal <= limit else base["p_reach_net"]
    return {
        "projected_mass_at_minimum": bottom,
        "moved_mass": gap,
        "projected_p_loss20": p,
        "projected_quantiles_nanoton": q,
        "projected_p_reach_net": reach,
    }


def attach(bundle, support, row, prefix):
    cash = row.get("cash15")
    if not cash:
        return
    sums, registered = support
    cash["support_method"] = METHOD
    cash["support_precedes_launch"] = registered < row["t0"] * 10**9
    for item in cash["by_nanoton"].values():
        if item is not None:
            item["curve_scenario"] = None
    # A missing state cannot safely be replaced by an empty pool.
    if prefix is None:
        return
    try:
        state = support_bound.snapshot(prefix)
    except (ValueError, TypeError, KeyError):
        return
    if state is None:
        return
    for k, item in cash["by_nanoton"].items():
        if item is None:
            continue
        size = int(k)
        profile = row["profiles"][k]
        try:
            minimum = support_bound.minimum(state, size)
        except ValueError:
            continue
        require(int(profile["min_out_raw"]) == minimum, "Inconsistent quote constraint")
        try:
            case = support_bound.static_stress(state, size)
        except ValueError:
            # Very coarse units can round the entry to zero. This optional
            # bound is undefined there. Retain the original payout forecast.
            continue
        if case is None or case["lower_nt"] <= -size - cash_curve.COST:
            continue
        r = row["v3_plus"]["by_nanoton"][k]
        law = [profile["events"][v] for v in release.core.EVENTS]
        distribution = bundle[1][k].distribution(
            state[4], law, r["p_stressed_loss20"], r["p_stressed_positive"]
        )
        item["curve_scenario"] = {
            **case,
            **project(distribution, item, case["lower_nt"], sums),
            "execution_allowed": False,
            "used_in_policy": False,
            "conditional_on_ordinary_exit": True,
        }
