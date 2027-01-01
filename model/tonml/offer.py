"""Joint probability of a quote under a cap and a net terminal return.

The entry and exit share a trajectory. Both remain integer curve simulations.
No model in this module can submit, price a DEX trade or confirm a wallet fill.
"""

from __future__ import annotations

import math

from . import entry_model as em
from . import price as p
from . import scenario_curve as c
from .core import HOME, TON, read, require
from .mark_plan import COST

BASE = HOME / "offer"
PLAN = "a3e096e325934ce3c3e6aba56b5260610f45c76896bfcbdda5edc741b2cece8d"
RELEASE = "6a345b10850a83c1ba16d02d7a8f4e7da8acf8e95578c9e62a1ca086d39332c8"
PRODUCT = "naive_product"
VARIANTS = (PRODUCT, "raw", "project", "moves")
SPLITS = ("current", "moves")
CAPS = (200, 500, 1000)
RATIOS = tuple((10000 + n, 10000) for n in CAPS)
LEVELS = (0, 20, 50, 100, 300)


def design():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["state"] == c.TAPE_SHA
        and doc["stake_nanoton"] == TON
        and doc["cost"] == COST
        and tuple(doc["caps_bps"]) == CAPS
        and tuple(doc["levels"]) == LEVELS
        and tuple(doc["learners"]) == SPLITS
        and tuple(doc["variants"]) == VARIANTS,
        "Different joint study",
    )
    return doc


def path(state):
    """Sufficient post-decision reserve changes, distinct from the feature projection."""
    if state["reason_before"]:
        return (0, 1, 0, 0)
    b = state["parameters"]["beta"]
    y = b + state["r60"]
    entry = b + state["r65"]
    if state["reason_during"]:
        peak = final = 0
    else:
        peak = b + state["peak_raised"]
        final = b + state["r245"]
    common = math.gcd(entry, y, peak, final)
    return entry // common, y // common, peak // common, final // common


def context(s, size, caps=RATIOS):
    offered, x, y, credit, queries = em.context(s, size, caps)
    p = s["parameters"]
    return (
        p["alpha"],
        p["beta"],
        x,
        y,
        credit,
        10000 + p["base_fee_bps"],
        p["alpha"] - p["on_sell_supply"],
        p["raising_funds"] + p["beta"],
        size,
        offered,
        queries,
    )


def project(ctx, atom):
    """Output units acquired (0 if unavailable) and terminal net nanoton (None if unmarked)."""
    a, b, x, y, credit, fee, min_x, max_y, size, eligible, _ = ctx
    num, den, peak, exit_ = atom
    if not eligible or not num:
        return 0, None
    x1, y1 = em.project(a, x, y, num, den)
    u = x1 * credit // (y1 + credit)
    if not u or x1 - u <= min_x or y1 + credit >= max_y:
        return 0, None
    if not peak or not exit_:
        return u, None
    xp, yp = em.project(a, x, y, peak, den) if peak != num else (x1, y1)
    if xp - u <= min_x or yp + credit >= max_y:
        return u, None
    x2, y2 = em.project(a, x, y, exit_, den) if exit_ != peak else (xp, yp)
    if x2 - u <= min_x or y2 + credit >= max_y or y2 < b:
        return u, None
    gross = (y2 + credit) * u // x2
    if gross > y2 - b + credit:
        return u, None
    proceeds = gross * 10000 // fee
    return (u, proceeds - size - COST) if proceeds else (u, None)


def realized(state, size=TON, caps=RATIOS, levels=LEVELS):
    ratio = p.entry_ratio(state, size)
    net = c.net(state, size)
    passed = tuple(int(p.within(ratio, num, den)) for num, den in caps)
    hit = tuple(int(p.observed(net, size, k)) for k in levels)
    return passed, hit


def self_check(state):
    ctx = context(em.minute(state), TON)
    units, net = project(ctx, path(state))
    entry, hits = realized(state)
    quote = tuple(int(units >= need and not blocked) for need, _, blocked in ctx[-1])
    targets = tuple(int(p.observed(net, TON, k)) for k in LEVELS)
    return dict(
        entry=int(quote != entry),
        net=int(targets != hits),
        missing=int((net is None) != (c.net(state, TON) is None)),
        raw=int(net != c.net(state, TON)),
    )


def parts(atom):
    a, b, _, z = atom

    def changes(num, den):
        ok = num > 0 and den > 0
        return [
            ok,
            ok and num == den,
            ok and num > den,
            ok and num < den,
            *(ok and 1000 * num >= (1000 + t) * den for t in (10, 25, 100)),
            *(ok and 1000 * num <= (1000 - t) * den for t in (10, 25, 100)),
        ]

    return [*changes(a, b), *changes(z, a)]


def manifest(root=None):
    from pathlib import Path

    out = BASE if root is None else Path(root)
    doc = read(out / "release/release.json", RELEASE if root is None else None)
    require(
        doc["plan"] == PLAN
        and doc["selected"] in ("project", "moves", None)
        and not doc["execution_allowed"],
        "Incorrect offer release",
    )
    return out, doc


def load(tag=None, root=None):
    import gzip
    import json
    from hashlib import sha256

    from .horizon_model import validate_tree

    out, doc = manifest(root)
    tag = tag or doc["selected"] or "moves"
    require(tag in ("moves", "project"), "Only projected joint methods available")
    fit = read(out / "fit/fit.json", doc["fit_sha256"])
    original = read(p.BASE / "fits/current/fit.json", design()["price_fit"])
    require(
        fit["plan"] == PLAN
        and fit["data_sha256"] == original["data_sha256"]
        and not fit["execution_allowed"],
        "Unbound model",
    )
    release = fit["release"]
    key = "moves" if tag == "moves" else "current"
    sha = release["pins"][key]
    if tag == "moves":
        with gzip.open(out / "fit/moves.json.gz", "rb") as f:
            blob = f.read(16_000_001)
        require(len(blob) <= 16_000_000 and sha256(blob).hexdigest() == sha, "Bad movement trees")
        trees = json.loads(blob)
    else:
        from .core import encode

        with gzip.open(p.BASE / "fits/current/forest.json.gz", "rb") as f:
            blob = f.read(p.LIMIT + 1)
        require(
            len(blob) <= p.LIMIT and sha256(blob).hexdigest() == original["release"]["model_sha256"],
            "Bad historical tree bundle",
        )
        trees = p.validate(json.loads(blob))["trees"]
        require(sha256(encode(trees)).hexdigest() == sha, "Different direct forest")
    rows = [s for s in c.rows() if c.eligible(s, TON // 10)]
    rows.sort(key=lambda s: (s["t0"], s["jetton"]))
    from .core import END, encode

    keys = [(s["t0"], s["jetton"], s["t0"] + END) for s in rows]
    recipe = p.design()["training"]
    require(
        len(trees) == recipe["trees"]
        and sha256(b"".join(map(encode, keys))).hexdigest() == release["keys_sha256"]
        and release["n"] == len(rows) == len(set(k[1] for k in keys))
        and max(k[2] for k in keys) <= release["cutoff"] == p.CUTOFF,
        "Misaligned historical examples",
    )
    for tree in trees:
        validate_tree(tree, len(rows))
    return dict(
        tag=tag,
        sha=sha,
        preferred=doc["selected"],
        trees=trees,
        support=list(map(path, rows)),
        pseudo=recipe["prior_equivalent_cases"],
        jettons=frozenset(v["jetton"] for v in rows),
    )


def rate(weights, bias, local, size, marks, queries, levels):
    """Report one coherent grid, keeping joint and conditional uncertainty separate."""
    answers = []
    for needed, now, blocked in queries:
        passed = [] if blocked else [i for i, (units, _) in enumerate(marks) if units >= needed]
        mass = math.fsum(weights[i] for i in passed)
        gate = 0.0 if blocked else mass + bias
        ess = mass**2 / math.fsum(weights[i] ** 2 for i in passed) if mass else 0.0
        data = dict(
            p_entry=gate,
            entry_now=now,
            below_minimum=blocked,
            entry_effective_support=ess,
            entry_count=len(passed),
            targets={},
        )
        for l in levels:
            hit = [i for i in passed if p.observed(marks[i][1], size, l)]
            joint = 0.0 if blocked else math.fsum(weights[i] for i in hit) + bias / 2
            observed = sum(i in local for i in hit)
            data["targets"][str(l)] = dict(
                joint=joint,
                given_entry=joint / gate if passed and gate else None,
                hits=len(hit),
                nearby=observed,
                thin=not blocked and (len(hit) < 25 or observed < 5 or ess < 50),
            )
        answers.append(data)
    return answers


def forecast(prefix, model, *, amounts=(TON,), caps=RATIOS, levels=LEVELS, decimals=None):
    from fractions import Fraction

    from .core import iso
    from .market import market_inputs
    from .serving import boundary

    boundary(prefix)
    features = market_inputs(prefix)
    require(
        features["t0"] >= p.CUTOFF and features["jetton"] not in model["jettons"],
        "Outside forecast window",
    )
    require(
        1 <= len(amounts) <= 12
        and len(set(amounts)) == len(amounts)
        and all(type(v) is int and c.MIN_SIZE <= v <= c.MAX_SIZE for v in amounts),
        "Invalid TON amounts",
    )
    require(
        1 <= len(caps) <= 16
        and all(type(n) is type(den) is int and min(n, den) > 0 for n, den in caps)
        and all(a * d < b * c1 for (a, c1), (b, d) in zip(caps, caps[1:])),
        "Use distinct increasing price caps",
    )
    require(
        1 <= len(levels) <= 16
        and list(levels) == sorted(set(levels))
        and all(type(l) is int and 0 <= l <= 100000 for l in levels),
        "Invalid return levels",
    )
    require(decimals is None or type(decimals) is int and 0 <= decimals <= 30, "Invalid decimals")
    minute = em.state(prefix)
    report = dict(
        jetton=features["jetton"],
        decision=iso(features["t0"] + 60),
        training_cutoff=iso(p.CUTOFF),
        stake_unit="nanoton",
        age_entry=65,
        age_exit=245,
        price_unit="TON_per_million_jettons",
        model_sha256=model["sha"],
        method=model["tag"],
        study_choice=model["preferred"],
        execution_allowed=False,
        verified_on_chain=False,
        diagnostic_only=True,
        cost_nanoton=COST,
        basis="quote_under_cap_and_net_return_not_execution",
        amounts=[],
    )
    if not c.eligible(minute, TON // 10):
        return dict(report, status="unavailable", reason="outside_training_eligibility")
    spot = p.spot_fraction(prefix, decimals) if decimals is not None else None
    report.update(status="ok", spot_ton=float(spot) if spot else None, decimals=decimals)
    weights, bias, local = p.mix(model["trees"], features, len(model["support"]), model["pseudo"])
    for size in amounts:
        ctx = context(minute, size, caps)
        amount = dict(amount_nanoton=size, eligible=ctx[-2], limits=[])
        report["amounts"].append(amount)
        if not ctx[-2]:
            continue
        marks = [project(ctx, atom) for atom in model["support"]]
        values = rate(weights, bias, local, size, marks, ctx[-1], levels)
        for v, (num, den) in zip(values, caps, strict=True):
            ratio = Fraction(num, den)
            v.update(
                ratio=float(ratio),
                price_ton=float(spot * ratio) if spot else None,
                studied_cap=size == TON and ratio in {Fraction(a, b) for a, b in RATIOS},
            )
            amount["limits"].append(v)
    return report
