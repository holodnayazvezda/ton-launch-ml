"""First-minute TON net-return distributions across stake sizes.

The input counterfactual is a transaction amount in integer nanoton. Neither
a minimum entry price nor an instruction to place an order is inferred here.
"""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

from . import domain as u
from . import entry_model as entry
from . import ladder as m
from . import price as p
from . import scenario_curve as c
from .core import HOME, TON, encode, iso, read, require
from .market import market_inputs
from .score import logistic
from .serving import boundary

BASE = HOME / "size_curve"
PLAN = "88b2eff1c3c4322248a93f9f52097b5aacad03980aa3003b6f3165e85de7c630"
SEAL = "486d5a528eecb232cd0ac90bb882093068584ab8b474f4f5dd8e14e3ac406324"
TAGS = ("expanded", "bends", "detail")
SIZES = (*m.SIZES, 2 * TON, 5 * TON, 10 * TON, 25 * TON)
BETWEEN = (750000000, 3 * TON, 7500000000, 15 * TON)
GRID = tuple(sorted(SIZES + BETWEEN))
LEVELS = (0, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300)
COLUMNS = u.columns("flow")
HINGE = (
    "buyers",
    "sellers",
    "buy_ton",
    "sell_ton",
    "active_seconds",
    "late_buy_ton",
    "new_buyers_half2",
    "initial_ton",
    "requester_sales_ton",
    "other_inflow_ton",
    "idle_buy_seconds",
    "buy_hhi",
    "last_10_buy",
    "reserve_momentum",
    "realized_volatility",
)
INDICES = tuple(COLUMNS.index(k) for k in HINGE)
LEGACY = u.LEGACY


def design():
    doc = read(BASE / "plan.json", PLAN)
    source = doc["inputs"]
    require(
        source["flow"] == u.SEAL
        and source["standard"] == m.PLAN
        and source["curve"] == p.FROZEN
        and source["schema"] == p.PLAN
        and tuple(source["columns"]) == COLUMNS
        and tuple(doc["hinge"]) == HINGE
        and tuple(doc["amounts"]) == SIZES
        and tuple(doc["curve_reference"]) == p.SIZES
        and tuple(doc["between"]) == BETWEEN
        and not set(SIZES).intersection(BETWEEN)
        and tuple(doc["methods"]) == TAGS
        and tuple(doc["detailed"]) == LEVELS
        and tuple(doc["levels"]) == m.LEVELS
        and doc["clock"] == [60, 65, 245]
        and doc["cost"] == m.COST
        and doc["execution_allowed"] is False,
        "Unregistered size experiment",
    )
    return doc


def levels(tag):
    require(tag in TAGS, "Unknown size model")
    return LEVELS if tag == "detail" else m.LEVELS


def columns(tag):
    levels(tag)
    return list(COLUMNS) + (
        []
        if tag == "expanded"
        else [f"{v}_{key}" for key in HINGE for v in ("hinge_zero", "hinge_one", "is_zero")]
    )


def check_size(amount):
    require(
        type(amount) is int and SIZES[0] <= amount <= SIZES[-1],
        "Size model supports 0.1 to 25 TON in integer nanoton",
    )


def vector(x, center, scale, tag):
    raw = u.vector(x, COLUMNS)
    z = m.normalize(raw, center, scale)
    if tag == "expanded":
        return z
    require(tag in TAGS, "Unknown basis")
    return z + tuple(
        0.4 * v for i in INDICES for v in (max(0.0, z[i]), max(0.0, z[i] - 1.0), float(raw[i] == 0))
    )


def barriers(x, size, grid):
    """Continuous reserve estimates are features only. Labels use integer trades."""
    check_size(size)
    require(grid in (m.LEVELS, LEVELS), "Bad net targets")
    reserve, fee = float(x["reserve_ton"]), float(x["base_fee_bps"])
    require(
        math.isfinite(reserve) and reserve > 0 and fee.is_integer() and 0 <= fee < 10000,
        "Bad first-minute reserve",
    )
    factor = 1 + fee / 10000
    credit = size / TON / factor
    moves = tuple(
        math.sqrt(
            credit * credit / 4
            + (1 + m.COST / size + level / 100) * factor * factor * reserve * (reserve + credit)
        )
        - credit / 2
        - reserve
        for level in grid
    )
    require(
        all(math.isfinite(b) and a < b for a, b in zip((0, *moves[:-1]), moves, strict=True)),
        "No increasing reserve targets",
    )
    return tuple(math.log(b / a) for a, b in zip((30, *moves[:-1]), moves, strict=True))


def validate(model):
    tag = model["tag"]
    variables = columns(tag)
    grid = levels(tag)
    require(
        model["columns"] == variables
        and model["base"] == u.SEAL
        and model["plan"] == PLAN
        and model["factory"] == m.FACTORY
        and model["execution_allowed"] is False
        and model["latest_available"] <= model["cutoff"] <= u.FINAL
        and tuple(model["sizes"]) == SIZES
        and set(model["auxiliary"]) == set(LEGACY)
        and model["fit_n"] == sum(model["domains"].values())
        and len(model["center"]) == len(model["scale"]) == len(COLUMNS)
        and all(math.isfinite(v) for v in model["center"] + model["scale"])
        and min(model["scale"]) > 0
        and tuple(step["level"] for step in model["steps"]) == grid
        and 0 <= model["max_gradient"] <= 0.003
        and model["exposure"] > 0,
        "Invalid response design or convergence",
    )
    vectors = [
        model["common"],
        *(s["deviation"] for s in model["steps"]),
        *(s["slope"] for s in model["auxiliary"].values()),
    ]
    require(
        all(len(row) == len(variables) and all(math.isfinite(v) for v in row) for row in vectors)
        and all(
            math.isfinite(step["intercept"]) and math.isfinite(step["barrier"])
            for step in model["steps"]
        )
        and all(
            len(q["intercept"]) == len(grid) and all(math.isfinite(b) for b in q["intercept"])
            for q in model["auxiliary"].values()
        ),
        "Invalid size coefficients",
    )
    for size, q in zip(SIZES, model["support"], strict=True):
        hits = q["hits"]
        require(
            q["size"] == size
            and 0 < q["eligible"] <= model["fit_n"]
            and len(hits) == len(grid)
            and q["eligible"] >= q["known"] >= hits[0]
            and hits == sorted(hits, reverse=True)
            and all(type(n) is int and n >= 0 for n in hits),
            "Inconsistent training support",
        )
    return model


def intercepts(model, x, *, diagnostic_flow=False):
    """Constant part of each stage logit for all sizes of one launch."""
    require(
        type(x["t0"]) is int
        and x["t0"] >= model["cutoff"]
        and not x["graduated_60s"]
        and not x["no_entry"],
        "Unready or ineligible observation",
    )
    if diagnostic_flow:
        require(model["tag"] == "flow" and model["plan"] == u.PLAN, "Bad flow reference")
    tag = "expanded" if diagnostic_flow else model["tag"]
    z = vector(x, model["center"], model["scale"], tag)

    def dot(v):
        return math.fsum(a * b for a, b in zip(z, v, strict=True))

    common = dot(model["common"])
    return [(v["intercept"], v["barrier"], common, dot(v["deviation"])) for v in model["steps"]]


def rates(x, amount, grid, params):
    out = {}
    mass = 1.0
    for level, movement, (b, slope, common, local) in zip(
        grid, barriers(x, amount, grid), params, strict=True
    ):
        mass *= logistic(b + slope * movement + common + local)
        out[level] = mass
    require(0 < mass <= 1, "Invalid cumulative probability")
    return out


def release(root=None):
    out = BASE if root is None else Path(root)
    require(root is not None or SEAL, "No published size model")
    seal = read(out / "seal.json", SEAL if root is None else None)
    require(seal["plan"] == PLAN and not seal["execution_allowed"], "Unbound size model")
    return out, seal


def report(root=None):
    out, info = release(root)
    return read(out / "report.json", info["report"])


def load(tag=None, *, root=None):
    design()
    out, info = release(root)
    choice = tag or info["candidate"]
    require(choice in TAGS, "Missing study variant")
    key = f"fits/{choice}/model.json"
    pin = info["files"][key]
    model = validate(read(out / key, pin))
    require(
        model["tag"] == choice and model["fit_n"] == 22923 and model["cutoff"] == u.FINAL,
        "Incorrect final size model",
    )
    return dict(model=model, sha=pin, passed=info["passed"], candidate=info["candidate"])


def support(model, size):
    """Bracket an off-grid amount with training counts, never invent a sample size."""
    check_size(size)
    bounds = {max(s for s in SIZES if s <= size), min(s for s in SIZES if s >= size)}
    return [dict(s, hits=s["hits"][:]) for s in model["support"] if s["size"] in bounds]


def forecast(prefix, bundle, *, amounts=SIZES):
    boundary(prefix)
    features = market_inputs(prefix)
    state = entry.state(prefix)
    model = bundle["model"]
    tag = model["tag"]
    require(
        sha256(encode(model, pretty=True)).hexdigest() == bundle["sha"]
        and features["t0"] >= model["cutoff"],
        "Wrong parameters or observation cutoff",
    )
    require(
        1 <= len(amounts) <= 16 and len(set(amounts)) == len(amounts), "Use 1 to 16 distinct amounts"
    )
    for s in amounts:
        check_size(s)
    result = dict(
        jetton=features["jetton"],
        t0=features["t0"],
        decision=iso(features["t0"] + 60),
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        model_sha256=bundle["sha"],
        execution_allowed=False,
        verified_on_chain=False,
        study=PLAN,
        age_entry=65,
        age_exit=245,
        eligible=c.eligible(state, SIZES[0]),
        fee_bps=state["parameters"]["base_fee_bps"],
        cost_nanoton=m.COST,
        training_cutoff=iso(model["cutoff"]),
        fit_n=model["fit_n"],
        method=tag,
        levels=list(levels(tag)),
        stake_unit="nanoton",
        amounts=[],
        basis="net_gain_on_historical_curve_not_settlement",
        registered_comparisons=bundle["passed"] if tag == bundle["candidate"] else None,
    )
    if not result["eligible"]:
        return dict(result, status="unavailable")
    params = intercepts(model, features)
    for size in amounts:
        eligible = c.eligible(state, size)
        row = dict(
            amount_nanoton=size,
            eligible=eligible,
            training_amount=size in SIZES,
            tested_amount=size in GRID,
            stress_only=size > TON,
            targets={},
        )
        result["amounts"].append(row)
        if eligible:
            limits = support(model, size)
            row["support"] = limits
            for j, (k, v) in enumerate(rates(features, size, levels(tag), params).items()):
                low = min(s["hits"][j] for s in limits)
                row["targets"][str(k)] = dict(
                    p=v, thin=low < 25, unsupported=all(s["hits"][j] == 0 for s in limits)
                )
    return dict(result, status="ok")
