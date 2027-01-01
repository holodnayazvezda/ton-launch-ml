"""Offline distribution of TON curve prices and mark scenarios for one observed minute.

Trees partition with one subset and estimate using the other. The same nonnegative
weights index complete past histories for every requested size and price level.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from . import scenario_curve as curve
from .core import END, HOME, TON, iso, read, require, utc
from .mark_plan import COST
from .market import FACTORY, FULL, market_inputs
from .price_seals import RELEASE as FROZEN
from .score import compress
from .serving import boundary

BASE = HOME / "price"
PLAN = "62a9a45a57d541f6c206e1203abf0b643d255d67cb394e6dae11c7156433a4f9"
CUTOFF = utc("2026-12-28")
SIZES = (100000000, 500000000, TON, 2 * TON, 5 * TON, 10 * TON, 25 * TON)
LEVELS = (0, 20, 50, 100, 300)
PRICES = (5, 20, 50, 100, 300)
LIMITS = (200, 500, 1000)
TAGS = ("current", "plus_v30", "plus_all")
OUTPUT = (("peak", "max"), ("final", "final"))
LIMIT = 90_000_000


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["timing"] == [60, 65, 245]
        and spec["cost"] == COST
        and tuple(spec["sizes_nanoton"]) == SIZES
        and tuple(spec["levels"]) == LEVELS
        and tuple(spec["entry_limit_bps"]) == LIMITS
        and tuple(spec["price_levels"]) == PRICES
        and tuple(spec["training"]["variants"]) == TAGS,
        "Changed probability study",
    )
    return spec


def observed(net, size, pct):
    """0 means a strictly positive mark. Other levels include equality."""
    return net is not None and (net > 0 if pct == 0 else net * 100 >= size * pct)


def entry_ratio(tape, size):
    """Effective hypothetical purchase quote at 65 / marginal price at 60. No fill assumption."""
    p = tape["parameters"]
    if tape["reason_before"] or not curve.eligible(tape, size):
        return None
    credit = size * 10000 // (10000 + p["base_fee_bps"])
    units = (p["alpha"] - tape["s65"]) * credit // (p["beta"] + tape["r65"] + credit)
    if (
        not units
        or tape["s65"] + units >= p["on_sell_supply"]
        or tape["r65"] + credit >= p["raising_funds"]
    ):
        return None
    return size * (p["alpha"] - tape["s60"]), units * (p["beta"] + tape["r60"])


def within(ratio, num, den):
    return ratio is not None and ratio[0] * den <= num * ratio[1]


def above(path, kind, num, den):
    n = path[kind + "_num"]
    return n is not None and n * den >= num * path[kind + "_den"]


def column(size, level):
    return f"s{size}_p{level}"


def targets(s, h):
    """Target columns for the registered comparisons. Never part of the feature schema."""
    marks = curve.batch(s, SIZES)
    out = {}
    for size, net in zip(SIZES, marks, strict=True):
        for level in LEVELS:
            out[column(size, level)] = int(observed(net, size, level))
    for label, key in OUTPUT:
        for level in PRICES:
            out[label + "_" + str(level)] = int(above(h, key, 100 + level, 100))
    entry = entry_ratio(s, TON)
    for bp in LIMITS:
        out["cap_" + str(bp)] = int(within(entry, 10000 + bp, 10000))
    return out


def inputs(x):
    """Match the float32 input to a scikit-learn tree, including exact threshold ties."""
    vals = [compress(float(x[k])) for k in FULL]
    require(all(math.isfinite(a) for a in vals), "Nonfinite launch feature")
    return struct.unpack("<" + "f" * len(vals), struct.pack("<" + "f" * len(vals), *vals))


def leaf(tree, z):
    k = 0
    for _ in range(32):
        node = tree[k]
        if len(node) == 1:
            return node[0]
        j, threshold, left, right = node
        k = left if z[j] <= threshold else right
    raise ValueError("Invalid tree")


def mix(trees, x, n, pseudo):
    """Return observation weights and the common half-count prior offset.

    For a leaf of size m, conditional scores are (leaf hits + pseudo *
    (estimation hits + 1/2)/(N + 1)) / (m + pseudo). No fitting rows
    contribute to the empirical distribution within their own tree.
    """
    z = inputs(x)
    w = [0.0] * n
    bias = 0.0
    local = set()
    for tree in trees:
        ids = leaf(tree, z)
        scale = 1 / (len(trees) * (len(ids) + pseudo))
        correction = pseudo * scale / (n - n // 2 + 1)
        bias += correction / 2
        for node in tree:
            if len(node) == 1:
                for i in node[0]:
                    w[i] += correction
        for i in ids:
            w[i] += scale
        local.update(ids)
    require(abs(math.fsum(w) + 2 * bias - 1) < 1e-10, "Distribution not normalized")
    return w, bias, local


def validate(model):
    spec = design()["training"]
    require(
        model["plan"] == PLAN
        and model["version"] in TAGS
        and model["factory"] == FACTORY
        and tuple(model["features"]) == FULL
        and model["cutoff"] == CUTOFF
        and model["pseudo"] == spec["prior_equivalent_cases"]
        and not model["execution_allowed"]
        and len(model["trees"]) == spec["trees"],
        "Wrong forest",
    )
    n = len(model["support"])
    require(
        n == model["fit_n"] and n >= 1000 and model["latest_label"] <= model["cutoff"],
        "Invalid history size",
    )
    unique = set()
    for case in model["support"]:
        s = case["state"]
        k = s["jetton"]
        require(
            k not in unique
            and s["t0"] + END <= case["available"] <= CUTOFF
            and case["path"]["jetton"] == k
            and case["path"]["t0"] == s["t0"]
            and curve.eligible(s, 100_000_000),
            "Leaked or duplicated trajectory",
        )
        unique.add(k)
    for tree in model["trees"]:
        seen = set()
        reach = {0}
        for j, node in enumerate(tree):
            require(j in reach and len(node) in (1, 4), "Invalid tree node")
            if len(node) == 1:
                ids = node[0]
                require(
                    all(type(i) is int and 0 <= i < n and i not in seen for i in ids), "Invalid leaf"
                )
                seen.update(ids)
            else:
                col, thr, left, right = node
                require(
                    type(col) is int
                    and 0 <= col < len(FULL)
                    and math.isfinite(thr)
                    and j < left < right < len(tree)
                    and left not in reach
                    and right not in reach,
                    "Bad split",
                )
                reach.update((left, right))
        require(
            len(seen) == sum(len(t[0]) for t in tree if len(t) == 1) == n - n // 2,
            "Not honest estimation leaves",
        )
    return model


def load(folder=None):
    root = Path(folder) if folder else BASE / "release"
    if folder is None:
        require(FROZEN, "The price study has not been released")
    lock = read(root / "release.json", FROZEN if folder is None else None)
    require(
        lock["plan"] == PLAN and lock["selected"] in ("current", "plus_all"),
        "Unregistered model selection",
    )
    path = root / "forest.json.gz"
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= LIMIT, "Bad price release"
    )
    with gzip.open(path, "rb") as f:
        blob = f.read(LIMIT + 1)
    require(
        len(blob) <= LIMIT and sha256(blob).hexdigest() == lock["model_sha256"], "Damaged price model"
    )
    model = validate(json.loads(blob))
    require(
        model["version"] == lock["selected"] and model["fit_n"] == lock["fit_n"],
        "Model and manifest differ",
    )
    return model, lock["model_sha256"]


def event(weights, bias, which, local):
    hits = [i for i, y in enumerate(which) if y]
    p = math.fsum(weights[i] for i in hits) + bias
    count = sum(i in local for i in hits)
    require(0 <= p <= 1, "Impossible forecast")
    return dict(p=p, hits=len(hits), local_hits=count, thin=len(hits) < 25 or count < 5)


def spot_fraction(prefix, decimals):
    """Marginal TON per one million displayed jettons at the decision boundary."""
    events = prefix["events"]
    s, r = (
        (events[-1]["circulating_supply_raw"], events[-1]["raised_funds_nanoton"]) if events else (0, 0)
    )
    p = prefix["launch"]["parameters"]
    return Fraction((p["beta"] + r) * 10 ** (decimals + 6), (p["alpha"] - s) * TON)


def forecast(
    prefix,
    model,
    sha,
    *,
    amounts=SIZES[:5],
    levels=LEVELS,
    price_levels=PRICES,
    targets_ton=(),
    decimals=None,
    cap_ton=None,
    limit_bps=500,
):
    """A price target is *not* net P&L. Return these two distinct forecast objects together."""
    boundary(prefix)
    x = market_inputs(prefix)
    require(
        x["t0"] >= model["cutoff"]
        and x["jetton"] not in {z["state"]["jetton"] for z in model["support"]},
        "Launch is not outside training history",
    )
    require(
        0 < len(amounts) <= 12
        and all(type(k) is int and curve.MIN_SIZE <= k <= curve.MAX_SIZE for k in amounts)
        and len(amounts) == len(set(amounts)),
        "Expected distinct stakes between 0.01 and 25 TON",
    )
    for group in (levels, price_levels):
        require(
            0 < len(group) <= 16
            and list(group) == sorted(set(group))
            and all(type(x) is int and 0 <= x <= 100000 for x in group),
            "Invalid ordered thresholds",
        )
    require(
        decimals is None or (type(decimals) is int and 0 <= decimals <= 30),
        "Decimals must be between 0 and 30",
    )
    require(
        not (targets_ton or cap_ton is not None) or decimals is not None,
        "Absolute prices need verified token decimals, pass --decimals",
    )
    require(
        len(targets_ton) <= 12
        and all(p > 0 for p in targets_ton)
        and (cap_ton is None or cap_ton > 0)
        and type(limit_bps) is int
        and 0 <= limit_bps <= 100000,
        "Invalid price or limit",
    )
    anchor = curve.decision(prefix, curve.MIN_SIZE, decimals=decimals)
    report = dict(
        jetton=x["jetton"],
        activated=iso(x["t0"]),
        decision=iso(x["t0"] + 60),
        price_unit="TON_per_million_jettons",
        decimals=decimals,
        training_cutoff=iso(model["cutoff"]),
        model_sha256=sha,
        fit_n=model["fit_n"],
        version=model["version"],
        cost_nanoton=COST,
        execution_allowed=False,
        verified_on_chain=False,
        entry_seconds=65,
        exit_seconds=245,
        price_basis="marginal_before_curve_fees_without_own_trade",
        net_basis="historical_curve_quote_after_fees_plus_fixed_cost_not_execution",
        prices=[],
        amounts=[],
    )
    if not anchor["eligible"]:
        return dict(report, status="unavailable", reason=anchor["decision_reason"])
    spot = spot_fraction(prefix, decimals if decimals is not None else 9)
    cap = Fraction(cap_ton) / spot if cap_ton is not None else Fraction(10000 + limit_bps, 10000)
    support = model["support"]
    n = len(support)
    w, bias, local = mix(model["trees"], x, n, model["pseudo"])
    mass = math.fsum(w)
    report.update(
        status="ok",
        spot_ton=float(spot) if decimals is not None else None,
        market_cap_ton=anchor["decision_cap_ton"],
        base_fee_bps=anchor["base_fee_bps"],
        local_launches=len(local),
        weight_ess=mass**2 / math.fsum(q * q for q in w),
        cap_ratio=float(cap),
        cap_ton=float(cap * spot) if decimals is not None else None,
    )

    def rate(flags):
        return event(w, bias, flags, local)

    queries = [(Fraction(100 + k, 100), k) for k in price_levels] + [
        (Fraction(z) / spot, None) for z in targets_ton
    ]
    for factor, level in queries:
        num, den = factor.as_integer_ratio()
        record = dict(
            relative_change_pct=level if level is not None else float((factor - 1) * 100),
            target_ton=float(factor * spot) if decimals is not None else None,
        )
        for label, key in OUTPUT:
            record[label] = rate(above(z["path"], key, num, den) for z in support)
        require(record["final"]["p"] <= record["peak"]["p"], "Incoherent hit probabilities")
        report["prices"].append(record)
    report["p_missing_final"] = rate(z["path"]["final_num"] is None for z in support)["p"]
    for size in amounts:
        point = curve.decision(prefix, size, decimals=decimals)
        row = dict(
            amount_nanoton=size, eligible=bool(point["eligible"]), reason=point["decision_reason"]
        )
        report["amounts"].append(row)
        if not point["eligible"]:
            continue
        nets = [curve.net(z["state"], size) for z in support]
        any_entry = [entry_ratio(z["state"], size) for z in support]
        entry = [within(r, cap.numerator, cap.denominator) for r in any_entry]
        valid = [i for i, yes in enumerate(entry) if yes]
        denominator = math.fsum(w[i] for i in valid)
        n_eff = denominator**2 / math.fsum(w[i] ** 2 for i in valid) if denominator > 0 else 0
        events = {}
        for pct in levels:
            which = [observed(v, size, pct) for v in nets]
            item = rate(which)
            selected = [i for i in valid if which[i]]
            observed_support = sum(i in local for i in selected)
            item.update(
                under_cap_hits=len(selected),
                under_cap_local_hits=observed_support,
                p_given_cap=math.fsum(w[i] for i in selected) / denominator if denominator else None,
                conditional_thin=n_eff < 50 or len(selected) < 25 or observed_support < 5,
            )
            events[str(pct)] = item
        require(
            all(a["p"] >= b["p"] for a, b in zip(list(events.values()), list(events.values())[1:])),
            "Incoherent net levels",
        )
        mean = (
            math.fsum(
                z * (-size - COST if v is None else min(size, v)) for z, v in zip(w, nets, strict=True)
            )
            / mass
        )
        row.update(
            current_average_price_ton=point["decision_price_ton_per_million"]
            if decimals is not None
            else None,
            immediate_loss_ton=-point["immediate_nanoton"] / TON,
            credit_to_break_even_nanoton=point["credit_nanoton"],
            p_unavailable=rate(v is None for v in nets)["p"],
            p_loss20_or_unavailable=rate(v is None or 5 * v <= -size for v in nets)["p"],
            p_entry_at_or_below_cap=rate(entry)["p"],
            entry_cap_ess=n_eff,
            capped_mean_ton=mean / TON,
            net_levels=events,
            stress_only=size > TON,
        )
    return report
