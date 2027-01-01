"""A common distribution for all TON stakes and price limits on the same initial pool.

A projected trajectory has one mass, even if a different amount is queried.
Only the empirical distribution within a 1 TON, +5% cell is retained after
matching the neural anchor. A path without a terminal mark remains unmarked.
"""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

from . import price_joint as j
from . import price_net as pn
from . import price_net_risk as risk
from .core import HOME, TON, encode, iso, read, require
from .market import market_inputs
from .serving import boundary

BASE = HOME / "surface"
PLAN = "9f6b231280acdd4c84de0cf900ade8c0747cf23d4e882ec2aac6daa2006f5d66"
FIT = "c44af258ee56b92a97540d973a48de354a5853f115af44c6e65c1aef5dd657aa"
SEAL = "0bb00f8ecced670e3c40371cab57ab5981070c6ddfe8a48519bfca0b2834db1c"
SIZES = (TON // 10, TON // 4, TON // 2, TON, 2 * TON, 5 * TON, 10 * TON, 25 * TON)
ANCHOR = SIZES.index(TON)
CAPS = j.o.CAPS
TAGS = ("forest", "half", "full", "no_correction", "no_memory")
LIMITS = j.o.RATIOS
AI = 500
W = j.WIDTH
K = W * 2
HIGH = 2 * W
EMPTY = 3 * W
BINS = 4 * W
COST = j.o.COST
PRICES = tuple((10000 + n, 10000) for n in CAPS)


def design():
    spec = read(BASE / "plan.json", PLAN)
    seal = dict(
        joint=j.SEAL,
        tables=j.FIT,
        path=j.o.RELEASE,
        curve=j.o.c.TAPE_SHA,
        network=pn.SEAL,
        correction=risk.SEAL,
        choice=j.o.design()["price_fit"],
    )
    require(
        spec["inputs"] == seal
        and tuple(spec["amounts"]) == SIZES
        and tuple(spec["bps"]) == CAPS
        and spec["anchor"] == TON
        and spec["cost"] == COST == pn.COST
        and tuple(spec["classes"]) == j.NAMES
        and spec["clock"] == [60, 65, 245]
        and spec["n"] == 9886
        and not spec["execution_allowed"]
        and tuple(spec["methods"]) == TAGS
        and tuple(spec["levels"]) == j.o.LEVELS
        and CAPS[j.MAIN] == AI == pn.CAP
        and LIMITS == PRICES,
        "Incompatible joint probability study",
    )
    return spec


def anchor(code):
    """Combine the two qualifying price bands and the two other bands."""
    return code % W + W * (code >= HIGH)


def collapse(hist):
    require(len(hist) == BINS, "Wrong price/return table")
    return tuple(hist[i] + hist[i + W] for start in (0, HIGH) for i in range(start, start + W))


def match(mass, q, share):
    """Return multipliers of the *unnormalized* original path weights and excluded mass."""
    require(
        len(mass) == len(q) == K
        and all(math.isfinite(x) and 0 <= x <= 1 for x in q)
        and abs(math.fsum(q) - 1) < 1e-10
        and all(math.isfinite(x) and x >= 0 for x in mass)
        and 0 <= share <= 1,
        "Invalid anchor",
    )
    total = math.fsum(mass)
    available = math.fsum(p for p, m in zip(q, mass, strict=True) if m > 0)
    require(0 < total < 1.0000000001 and available > 0, "No matched support for the neural anchor")
    factors = [
        (1 - share) / total + share * p / available / m if m else 0.0
        for p, m in zip(q, mass, strict=True)
    ]
    require(
        all(math.isfinite(x) and x >= 0 for x in factors)
        and abs(math.fsum(w * k for w, k in zip(mass, factors, strict=True)) - 1) < 1e-10,
        "Lost probability while changing path weights",
    )
    return tuple(factors), max(0.0, 1 - available)


def ratio(q):
    require(
        type(q) is tuple and len(q) == 2 and all(type(i) is int and i > 0 for i in q),
        "Expected positive price fractions",
    )
    a, b = q
    require(a * 2 >= b and a <= 2 * b, "Limit must be between 50 and 200 percent of the observed spot")
    return a, b


def requests(amounts, caps):
    require(
        0 < len(amounts) <= 12
        and all(type(x) is int and SIZES[0] <= x <= SIZES[-1] for x in amounts)
        and len(amounts) == len(set(amounts)),
        "Use distinct sizes from 0.1 to 25 TON",
    )
    require(0 < len(caps) <= 24, "At most 24 prices")
    ratios = tuple(map(ratio, caps))
    require(
        all(a * d < b * c for (a, b), (c, d) in zip(ratios, ratios[1:])),
        "Price limits must increase strictly",
    )
    return ratios


def release(root=None):
    folder = BASE if root is None else Path(root).resolve()
    require(folder != BASE or SEAL, "Research has no locked release")
    summary = read(folder / "seal.json", SEAL if folder == BASE else None)
    require(
        summary["plan"] == PLAN
        and summary["n"] == 9886
        and summary["execution_allowed"] is False
        and summary["candidate"] == "half",
        "Wrong price surface release",
    )
    return folder, summary


def report(root=None):
    folder, meta = release(root)
    return read(folder / "report.json", meta["report"])


def load(*, history=None, expected=None, no_memory=False):
    design()
    _, published = release()
    forest = j.o.load("project")
    require(
        type(no_memory) is bool and (not no_memory or (history is None and expected is None)),
        "A ledger cannot be used with the no-memory comparison",
    )
    net = pn.load("plain") if no_memory else risk.load(history=history, expected=expected)
    require(
        forest["sha"] == published["projection"] and (no_memory or net.pin == published["risk"]),
        "Replaced trajectory or anchor",
    )
    return dict(forest=forest, net=net, passed=False if no_memory else published["passed"])


def pins(bundle):
    model = pn if isinstance(bundle["net"], pn.Bundle) else risk
    return dict(plan=PLAN, seal=SEAL, forest=bundle["forest"]["sha"], network=model.pins(bundle["net"]))


def weights(model, x, s, q):
    """Fit the query's posterior on the fixed 1 TON anchor only once."""
    ctx = j.o.context(s, TON)
    require(ctx[-2], "No reference price for the anchor")
    paths = model["support"]
    w, bias, near = j.o.p.mix(model["trees"], x, len(paths), model["pseudo"])
    cache = {}
    mass = [0.0] * K
    for atom, value in zip(paths, w, strict=True):
        if atom not in cache:
            cache[atom] = anchor(j.code(ctx, atom))
        mass[cache[atom]] += value
    require(abs(math.fsum(mass) + 2 * bias - 1) < 1e-10, "Wrong projection support")
    mult, unavailable = match(mass, q, 0.5)
    adjusted = [v * mult[cache[a]] for v, a in zip(w, paths, strict=True)]
    return adjusted, near, unavailable


def quote(s, size, caps, paths, posterior, near):
    ctx = j.o.context(s, size, caps)
    info = dict(amount_nanoton=size, eligible=ctx[-2], verified_grid_amount=size in SIZES)
    if not ctx[-2]:
        return dict(**info, limits=[], marginal=None)
    n = len(caps)
    hist = [0.0] * ((n + 1) * W)
    power = [0.0] * len(hist)
    local = [0] * len(hist)
    saved = {}
    for i, (atom, q) in enumerate(zip(paths, posterior, strict=True)):
        if atom not in saved:
            saved[atom] = j.code(ctx, atom)
        k = saved[atom]
        hist[k] += q
        power[k] += q * q
        if q > 0 and i in near:
            local[k] += 1
    require(abs(math.fsum(hist) - 1) < 1e-10, "Not a probability distribution")
    limits = []
    for i, ((a, b), (units, now, blocked)) in enumerate(zip(caps, ctx[-1], strict=True), 1):
        estimates = j.summary(hist, i)
        support = j.support(hist, power, local, i)
        require(
            not blocked or estimates["joint"]["entry"] == 0,
            "Impossible price assigned positive probability",
        )
        limits.append(
            dict(
                ratio=[a, b],
                minimum_raw=units,
                snapshot_passes=now,
                blocked=blocked,
                verified_grid=size in SIZES and any(a * d == b * c for c, d in LIMITS),
                support=support,
                thin=support["effective"] < 50 or support["nearby20"] < 5,
                **estimates,
            )
        )
    overall = j.summary(hist, n + 1)["joint"]
    overall.pop("entry")
    return dict(**info, limits=limits, marginal=overall)


def forecast(prefix, bundle, *, amounts=SIZES, caps=LIMITS):
    boundary(prefix)
    limits = requests(amounts, caps)
    x = market_inputs(prefix)
    s = j.o.em.state(prefix)
    plain = isinstance(bundle["net"], pn.Bundle)
    if plain:
        require(bundle["net"].tag == "plain" and not bundle["passed"], "Unexpected anchor method")
    base = (pn if plain else risk).forecast(prefix, bundle["net"])
    require(
        base["prefix_sha256"] == sha256(encode(prefix)).hexdigest()
        and base["jetton"] == x["jetton"]
        and not base["execution_allowed"]
        and base["amount_nanoton"] == TON
        and base["cap_bps"] == AI,
        "Mismatched reference quote",
    )
    result = dict(
        jetton=x["jetton"],
        t0=x["t0"],
        prefix_sha256=base["prefix_sha256"],
        schema="ton-price-amount-1",
        method="no_memory" if plain else "half",
        decision=iso(x["t0"] + 60),
        version=pins(bundle),
        age_entry=65,
        age_exit=245,
        cost_nanoton=COST,
        anchor_nanoton=TON,
        anchor_bps=AI,
        anchor_history=base.get("history"),
        criterion=bundle["passed"],
        execution_allowed=False,
        verified_on_chain=False,
    )
    if base["status"] != "ok":
        return dict(**result, status="unavailable", amounts=[], reason=base["reason"])
    model = bundle["forest"]
    require(x["jetton"] not in model["jettons"], "Cannot describe a training token as fresh")
    posterior, near, excluded = weights(model, x, s, base["hist"])
    rows = [quote(s, z, limits, model["support"], posterior, near) for z in amounts]
    return dict(**result, status="ok", unsupported_target_mass=excluded, amounts=rows)
