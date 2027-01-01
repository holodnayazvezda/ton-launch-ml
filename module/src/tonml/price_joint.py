"""One price, one clock and one distribution over outcomes. Offline quote research only."""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

from . import mixture, multihead
from . import offer as o
from .core import END, HOME, TON, encode, iso, read, require
from .market import market_inputs
from .serving import boundary

BASE = HOME / "price_joint"
PLAN = "3b43a9803f4c7f11a569fbb0c8e25ce9838746be4a8d924788b9c7f08e17471c"
FIT = "efb4b7f2ac59a3e9e0f48ed32c628b280d7a4c68623b478c826982a1468f9da4"
SEAL = "bf9857488f054bf709f077cff6b72843595d51b4c5ba20062cb4e4779f25508b"
WEIGHT = dict(forest=0.0, blend=0.5, network=1.0, stack=1.0)
NAMES = ("unmarked", "loss20", "moderate", "positive", "up20", "up50", "up100", "up300")
WIDTH = len(NAMES)
TIERS = (0, 0, 0, 1, 2, 3, 4, 5)
MAIN = 1


def design():
    d = read(BASE / "plan.json", PLAN)
    require(
        d["inputs"] == dict(project=o.RELEASE, scores=mixture.SEAL, plain=multihead.SEAL)
        and d["seconds"] == [60, 65, 245]
        and d["cost"] == o.COST
        and d["purge"] == END
        and d["stake"] == TON
        and tuple(d["net"]) == o.LEVELS
        and tuple(d["caps"]) == o.CAPS
        and tuple(d["outcomes"]) == NAMES
        and d["methods"] == WEIGHT
        and d["execution_allowed"] is False,
        "Different joint-quote task",
    )
    return d


def bucket(net, stake=TON):
    require(type(stake) is int and TON // 10 <= stake <= 25 * TON, "Unsupported stake")
    if net is None:
        return 0
    if net * 5 <= -stake:
        return 1
    if net <= 0:
        return 2
    if net * 5 < stake:
        return 3
    if net * 2 < stake:
        return 4
    if net < stake:
        return 5
    return 6 if net < 3 * stake else 7


def band(ctx, units):
    return next(
        (i for i, (minimum, _, blocked) in enumerate(ctx[-1]) if not blocked and units >= minimum),
        len(ctx[-1]),
    )


def code(ctx, atom):
    units, net = o.project(ctx, atom)
    return WIDTH * band(ctx, units) + bucket(net, ctx[8])


def observation(state):
    """For scoring only. This function sees the outcome after the sealed minute."""
    ratio = o.p.entry_ratio(state, TON)
    mark = o.c.net(state, TON)
    i = next((k for k, r in enumerate(o.RATIOS) if o.p.within(ratio, *r)), len(o.CAPS))
    return dict(band=i, net=mark, category=bucket(mark))


def normalize(values):
    require(all(math.isfinite(x) and x >= 0 for x in values), "Invalid probability mass")
    total = math.fsum(values)
    require(total > 0, "Empty empirical distribution")
    return tuple(a / total for a in values)


def scale(hist, probs, method):
    """Adjust the six marginal tiers, preserving empirical conditional distributions within them."""
    require(method in WEIGHT and len(hist) >= 2 * WIDTH and len(hist) % WIDTH == 0, "Bad price table")
    rows = normalize(hist)
    if method == "forest":
        return rows
    q = mixture.ordered([probs[k] for k in o.LEVELS])
    target = tuple(a - b for a, b in zip((1.0, *q), (*q, 0.0), strict=True))
    sums = [0.0] * 6
    for i, w in enumerate(rows):
        sums[TIERS[i % WIDTH]] += w
    amount = WEIGHT[method]
    ratios = [(1 - amount) + amount * p / s if s > 0 else 0.0 for s, p in zip(sums, target, strict=True)]
    return normalize([v * ratios[TIERS[i % WIDTH]] for i, v in enumerate(rows)])


def summary(hist, right):
    require(1 <= right <= len(hist) // WIDTH, "Unknown price band")
    unconditional = tuple(math.fsum(hist[k : right * WIDTH : WIDTH]) for k in range(WIDTH))
    total = math.fsum(unconditional)

    def rate(index):
        return min(1.0, math.fsum(unconditional[index:]))

    values = dict(
        entry=min(1.0, total),
        unmarked=unconditional[0],
        loss20=unconditional[1],
        adverse=min(1.0, math.fsum(unconditional[:2])),
        positive=rate(3),
        up20=rate(4),
        up50=rate(5),
        up100=rate(6),
        up300=rate(7),
    )
    return dict(
        joint=values,
        given={
            k: (min(1.0, val / total) if total else None) for k, val in values.items() if k != "entry"
        },
    )


def support(hist, squares, local, right):
    stop = WIDTH * right
    mass = math.fsum(hist[:stop])
    power = math.fsum(squares[:stop])
    return dict(
        effective=(mass * mass / power if power else 0.0),
        nearby=sum(local[:stop]),
        nearby20=sum(v for i, v in enumerate(local[:stop]) if i % WIDTH >= 4),
    )


def rule(visible, estimates, support, *, timely=True):
    """A fixed watchlist filter for a probability experiment. Never an executable action."""
    p = estimates["joint"]["entry"]
    q = estimates["given"]
    reasons = []
    if not timely:
        reasons.append("late")
    if not visible:
        reasons.append("over_cap_now")
    if p < 0.5:
        reasons.append("cap_unlikely")
    if q["up20"] is None or q["up20"] < 0.1:
        reasons.append("target_unlikely")
    if q["adverse"] is None or q["adverse"] > 0.1:
        reasons.append("downside")
    if support["effective"] < 50 or support["nearby20"] < 5:
        reasons.append("thin")
    return reasons


def dist(model, x, ctx):
    w, bias, near = o.p.mix(model["trees"], x, len(model["support"]), model["pseudo"])
    length = WIDTH * (len(ctx[-1]) + 1)
    mass = [0.0] * length
    power = [0.0] * length
    local = [0] * length
    memo = {}
    for i, (atom, value) in enumerate(zip(model["support"], w, strict=True)):
        if atom not in memo:
            memo[atom] = code(ctx, atom)
        k = memo[atom]
        mass[k] += value
        power[k] += value**2
        if i in near:
            local[k] += 1
    require(abs(math.fsum(mass) + 2 * bias - 1) < 1e-10, "Inconsistent projection")
    return mass, power, local


def release(root=None):
    folder = BASE if root is None else Path(root)
    require(SEAL or root is not None, "Pending research release")
    d = read(folder / "release.json", SEAL if root is None else None)
    require(
        d["plan"] == PLAN and d["selected"] in ("forest", "blend") and d["execution_allowed"] is False,
        "Invalid price policy",
    )
    return folder, d


def report(root=None):
    folder, meta = release(root)
    return read(folder / "report.json", meta["report"])


def load():
    design()
    _, card = release()
    proj = o.load("project")
    net = multihead.load("plain")
    require(proj["sha"] == card["projection"] and net["pin"] == card["network"], "Changed model weights")
    return dict(projection=proj, net=net, method=card["selected"])


def forecast(prefix, bundle):
    """The registered 1 TON quote. Always report a separate unconstrained comparison."""
    boundary(prefix)
    features = market_inputs(prefix)
    model = bundle["projection"]
    require(
        features["jetton"] not in model["jettons"] and features["t0"] >= o.p.CUTOFF,
        "Price model is newer than the token",
    )
    out = dict(
        jetton=features["jetton"],
        t0=features["t0"],
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        decision=iso(features["t0"] + 60),
        method=bundle["method"],
        version=SEAL,
        amount_nanoton=TON,
        cost_nanoton=o.COST,
        execution_allowed=False,
        verified_on_chain=False,
    )
    minute = o.em.state(prefix)
    ctx = o.context(minute, TON)
    if (
        not ctx[-2]
        or not o.c.eligible(minute, TON // 10)
        or features["graduated_60s"]
        or features["no_entry"]
    ):
        return dict(out, status="unavailable", reason="no_quote")
    net = multihead.forecast(prefix, bundle["net"], amounts=(TON,))
    require(
        net["status"] == "ok"
        and net["prefix_sha256"] == out["prefix_sha256"]
        and not net["execution_allowed"]
        and net["amounts"][0]["eligible"],
        "Invalid neural prediction",
    )
    prob = net["amounts"][0]["probabilities"]
    mass, power, near = dist(model, features, ctx)
    values = scale(mass, prob, bundle["method"])
    limits = []
    for j, (cap, (minimum, passed, blocked)) in enumerate(zip(o.CAPS, ctx[-1], strict=True), 1):
        estimates = summary(values, j)
        evidence = support(mass, power, near, j)
        eligible = not blocked and estimates["joint"]["entry"] > 0
        limits.append(
            dict(
                cap_bps=cap,
                snapshot_passes=passed,
                minimum_raw=minimum,
                blocked=blocked,
                support=evidence,
                thin=not eligible or evidence["effective"] < 50 or evidence["nearby20"] < 5,
                **estimates,
            )
        )
    case = limits[MAIN]
    reasons = rule(case["snapshot_passes"], case, case["support"])
    return dict(
        out,
        status="ok",
        limits=limits,
        net_unconstrained=prob,
        empirical_unconstrained=summary(values, len(limits) + 1)["joint"],
        watchlist_reasons=reasons,
    )
