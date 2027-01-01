"""Portable ordinal model for Uranus curve marks at four fixed stakes, never orders.

python3 -S -m tonml.ladder         # historical replay, Python 3.11+, stdlib only
python3 -m tonml.ladder --refit    # additionally re-estimate all parameters with SciPy
"""

from __future__ import annotations

import math
from hashlib import sha256

from .barriers import market_key
from .core import END, HOME, OBSERVE, TON, encode, iso, read, require
from .mark_plan import COST, HOLD, LAG
from .market import FACTORY, FULL, breakeven, market_inputs
from .score import compress, logistic
from .sizes import SIZES

BASE = HOME / "ladder"
PLAN = "be2a3129b43faa92f48b66c6112fcba259b689d2e958115eb728a8d1f97181a9"
LOCK = "cf1b8b7bd5879671383da00a50ee22aebe380c0bd5239c5816d01cd219815f30"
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


def plan():
    spec = read(BASE / "plan.json", PLAN)
    require(
        tuple(spec["columns"]) == COLUMNS
        and set(COLUMNS) <= set(FULL)
        and spec["percent"] == list(LEVELS)
        and spec["sizes_nanoton"] == list(SIZES)
        and spec["overhead_nanoton"] == COST
        and spec["purge_seconds"] == END
        and spec["clock_seconds"] == [OBSERVE, OBSERVE + LAG, OBSERVE + LAG + HOLD],
        "Changed ordinal experiment",
    )
    return spec


def check_size(size):
    require(type(size) is int and size in SIZES, "Use a registered size in integer nanotons")


def targets(net, size):
    """Integer boundaries. An unknown price is not an observed threshold event."""
    check_size(size)
    require(net is None or type(net) is int and net > -size - COST, "Invalid marked proceeds")
    return tuple(
        int(net is not None and (net > 0 if k == 0 else 100 * net >= k * size)) for k in LEVELS
    )


def barriers(x, size):
    """Indicative extra reserve for each level, evaluated only on the first minute."""
    check_size(size)
    r = float(x["reserve_ton"])
    fee = float(x["base_fee_bps"])
    require(
        math.isfinite(r) and r > 0 and fee.is_integer() and 0 <= fee < 10_000,
        "Invalid reserve or fee",
    )
    f = 1 + fee / 10_000
    c = size / TON / f
    moves = tuple(
        math.sqrt(c * c / 4 + (1 + COST / size + k / 100) * f * f * r * (r + c)) - c / 2 - r
        for k in LEVELS
    )
    require(
        all(math.isfinite(b) and a < b for a, b in zip((0, *moves[:-1]), moves, strict=True)),
        "Invalid movement thresholds",
    )
    return tuple(math.log(b / a) for a, b in zip((30, *moves[:-1]), moves, strict=True))


def inputs(x):
    values = tuple(compress(float(x[k])) for k in COLUMNS)
    require(all(map(math.isfinite, values)), "Non-finite market information")
    return values


def normalize(values, center, scale):
    return tuple(
        max(-8.0, min(8.0, (v - mu) / sd)) for v, mu, sd in zip(values, center, scale, strict=True)
    )


def components(model, x, size_nanoton):
    """Per-step logits for an eligible observation. No input from a previous realized outcome."""
    check_size(size_nanoton)
    require(
        type(x["t0"]) is int and x["t0"] >= model["cutoff"],
        "Activation precedes the training cutoff",
    )
    require(not x["no_entry"] and not x["graduated_60s"], "Ineligible first minute")
    z = normalize(inputs(x), model["center"], model["scale"])
    common = math.fsum(a * b for a, b in zip(z, model["common"], strict=True))
    for j, b in zip(model["steps"], barriers(x, size_nanoton), strict=True):
        local = math.fsum(a * w for a, w in zip(z, j["deviation"], strict=True))
        yield j["intercept"] + j["barrier"] * b + common + local


def probabilities(model, x, size_nanoton):
    """Map level (%) to joint mark probability. Caller checks size eligibility before use."""
    values = {}
    mass = 1.0
    for level, logit in zip(LEVELS, components(model, x, size_nanoton), strict=True):
        mass *= logistic(logit)
        values[level] = mass
    return values


def validate(model, cutoff, n):
    def vector(v):
        return len(v) == len(COLUMNS) and all(map(math.isfinite, v))

    require(
        model["plan"] == PLAN
        and model["fit_n"] == n
        and model["cutoff"] == cutoff
        and model["latest_available"] <= cutoff
        and model["factory"] == FACTORY
        and sum(model["curve_counts"].values()) == n
        and vector(model["center"])
        and vector(model["scale"])
        and min(model["scale"]) > 0
        and vector(model["common"])
        and tuple(step["level"] for step in model["steps"]) == LEVELS
        and all(
            vector(j["deviation"]) and math.isfinite(j["intercept"]) and math.isfinite(j["barrier"])
            for j in model["steps"]
        ),
        "Invalid ladder parameters",
    )
    return model


def release():
    spec = plan()
    lock = read(BASE / "seal.json", LOCK)
    require(lock["plan"] == PLAN, "Unknown ladder release")
    return spec, lock


def load():
    spec, lock = release()
    sha = lock["files"]["model.json"]
    model = read(BASE / "model.json", sha)
    return validate(model, spec["final_cutoff"], spec["final_n"]), sha


def forecast(prefix, model, sha, size_nanoton=TON):
    """Verified prefix API. Same-second boundary events are never included in the decision."""
    check_size(size_nanoton)
    require(
        model["plan"] == PLAN and sha256(encode(model)).hexdigest() == sha,
        "Ladder model hash mismatch",
    )
    x = market_inputs(prefix)
    require(x["t0"] >= model["cutoff"], "Activation precedes the training cutoff")
    tail = prefix["events"][-1] if prefix["events"] else {}
    immediate, _ = breakeven(
        prefix["launch"]["parameters"],
        tail.get("circulating_supply_raw", 0),
        tail.get("raised_funds_nanoton", 0),
        stake=size_nanoton,
        cost=COST,
    )
    ok = not (x["no_entry"] or x["graduated_60s"]) and immediate is not None
    curve = market_key(x)
    return {
        "jetton": x["jetton"],
        "decision_utc": iso(x["t0"] + OBSERVE),
        "valid_from": iso(model["cutoff"]),
        "model": "ordinal_ladder",
        "model_sha256": sha,
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "fit_n": model["fit_n"],
        "curve_support": {"key": curve, "fit": model["curve_counts"].get(curve, 0)},
        "status": "ok" if ok else "unavailable",
        "size_nanoton": size_nanoton,
        "extra_cost_nanoton": COST,
        "entry_lag_seconds": LAG,
        "hold_seconds": HOLD,
        "probabilities": probabilities(model, x, size_nanoton) if ok else None,
        "target": "curve_mark_only",
        "availability_at_decision_verified": False,
        "execution_allowed": False,
    }


def verify(*, refit=False):
    from .ladder_check import verify_release

    return verify_release(refit=refit)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Re-estimate all eight fits locally")
    args = parser.parse_args()
    print(encode(verify(refit=args.refit), pretty=True).decode(), end="")


if __name__ == "__main__":
    main()
