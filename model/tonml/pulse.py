"""First-minute TON net marks from order-size, buyer and demand persistence signals."""

from __future__ import annotations

import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

from . import domain, entry_model, ladder, microtime, mixture, multihead, second_data
from . import scenario_curve as curve
from .core import HOME, TON, encode, iso, read, require
from .market import market_inputs
from .score import compress, logistic
from .serving import boundary

BASE = HOME / "pulse"
PLAN = "ffeccab746830d5542e703af8ea16a152b57af52f955ff5194aeb7805a668f67"
SEAL = "dc67f178a1b09cb696249c015617ac2bbe2af9d663d4ff2b060346f3ee8e741a"
TAGS = ("score", "actors", "pulse", "scrambled")
CANDIDATES = ("score", "actors", "pulse", "vote")
SEEDS = (32110, 91127, 62473)
HIDDEN = 24
LEVELS = ladder.LEVELS
STAGES = len(LEVELS)
CORE = multihead.WIDTH
ACTORS = (
    "need_20_ton",
    "other_volume_over_need",
    "other_max_over_need",
    "other_buy_count",
    "other_size_repetition",
    "other_size_mode",
    "other_busiest_second",
    "other_repeat_credit_share",
    "other_unmatched_buyers",
    "other_unmatched_over_need",
    "other_fast_exit_share",
    "other_early_kept_over_need",
    "other_fresh_15_count",
    "other_buy_idle",
    "other_sell_idle",
    "issuer_buy_fraction",
    "issuer_sales_over_buys",
    "other_unusual_size_share",
)
FILTERS = ("half_5", "half_18", "delta_6", "peak_4")
CHANNELS = microtime.CHANNELS[:6]
TEMPORAL = tuple(f"{k}_{j}" for k in CHANNELS for j in FILTERS)
DECAY = tuple(tuple(2 ** ((i - 59) / h) for i in range(60)) for h in (5, 18))
GATE = 0.5
BASE_NAMES = (*multihead.COLUMNS, *("origin_" + v for v in domain.LEGACY))


def design():
    doc = read(BASE / "plan.json", PLAN)
    src = doc["sealed"]
    fit = doc["fit"]
    require(
        doc["schema"] == "ton-pulse-1"
        and doc["execution_allowed"] is False
        and doc["clock"] == [60, 65, 245]
        and doc["cost"] == ladder.COST
        and tuple(doc["amounts"]) == ladder.SIZES
        and tuple(doc["levels"]) == LEVELS
        and src["seconds"] == second_data.SEAL
        and src["plain"] == multihead.SEAL
        and src["mix"] == mixture.SEAL
        and src["flow"] == domain.SEAL
        and tuple(doc["actors"]) == ACTORS
        and tuple(doc["filters"]) == FILTERS
        and tuple(doc["channels"]) == CHANNELS
        and tuple(doc["variants"]) == TAGS
        and tuple(fit["seeds"]) == SEEDS
        and fit["hidden"] == HIDDEN
        and fit["gate_amplitude"] == GATE
        and CORE == len(BASE_NAMES),
        "Unregistered first-minute experiment",
    )
    return doc


def names(tag):
    require(tag in TAGS, "Unknown demand model")
    if tag == "score":
        return BASE_NAMES
    return (*BASE_NAMES, *ACTORS, *(TEMPORAL if tag != "actors" else ()))


def actor_values(tape, x):
    """Aggregates only. A matching account or an unusual amount is not an ownership claim."""
    bps = x["base_fee_bps"]
    require(math.isfinite(bps) and int(bps) == bps, "Non-integer fee")
    fee = 10000 + int(bps)
    need = 30 * math.exp(math.fsum(ladder.barriers(x, TON)[:2]))
    bought = Counter()
    quoted = Counter()
    by_second = Counter()
    early = Counter()
    first = {}
    sold = set()
    quick = set()
    buyer_idle = seller_idle = 60
    prev = -1
    max_alias = 0
    repeat = outside = own = issuer_out = orders = unusual = largest = 0
    for t, q, who in tape:
        require(
            type(t) is type(q) is type(who) is int
            and 0 <= t < 60
            and prev <= t
            and 0 <= who <= max_alias + 1
            and q != 0,
            "Invalid local minute tape",
        )
        prev, max_alias = t, max(max_alias, who)
        if who == 0:
            own += max(0, q)
            issuer_out += max(0, -q)
        elif q > 0:
            if who in first:
                repeat += q
            first.setdefault(who, t)
            if t < 3:
                early[who] += q
            buyer_idle = 59 - t
            bought[who] += q
            quoted[q] += 1
            by_second[t] += 1
            largest = max(largest, q)
            outside += q
            orders += 1
            gross = (q * fee + 9999) // 10000
            unusual += int(gross % (TON // 10) != 0 or gross * 10000 // fee != q)
        else:
            seller_idle = 59 - t
            sold.add(who)
            if who in first and t - first[who] <= 6:
                quick.add(who)
    unpaired = first.keys() - sold
    scale = TON * need
    values = (
        need,
        outside / scale,
        largest / scale,
        orders,
        (orders - len(quoted)) / max(1, orders),
        max(quoted.values(), default=0) / max(1, orders),
        max(by_second.values(), default=0) / max(1, orders),
        repeat / max(1, outside),
        len(unpaired),
        sum(bought[w] for w in unpaired) / scale,
        len(quick) / max(1, len(first)),
        sum(early[w] for w in unpaired) / scale,
        sum(t >= 45 for t in first.values()),
        buyer_idle,
        seller_idle,
        own / max(1, own + outside),
        issuer_out / max(TON, own),
        unusual / max(1, orders),
    )
    return dict(zip(ACTORS, values, strict=True))


def convolutions(row):
    require(len(row) == 60 and all(map(math.isfinite, row)), "Expected sixty channel values")
    half = [math.fsum(a * b for a, b in zip(w, row, strict=True)) for w in DECAY]
    delta = math.fsum(row[-6:]) - math.fsum(row[-12:-6])
    peak = max(abs(math.fsum(row[i : i + 4])) for i in range(57))
    return *half, delta, peak


def time_filters(channels, *, scramble=False):
    require(len(channels) >= len(CHANNELS), "Missing time channels")
    return tuple(
        x
        for ch in channels[: len(CHANNELS)]
        for x in convolutions(microtime.permute(ch) if scramble else ch)
    )


def extra_values(tag, tape, x):
    names(tag)
    if tag == "score":
        return ()
    actors = tuple(compress(v) for v in actor_values(tape, x).values())
    if tag == "actors":
        return actors
    return actors + time_filters(microtime.channels(tape), scramble=tag == "scrambled")


def extra_normalized(raw, center, sd):
    return tuple(
        max(-6.0, min(6.0, (x - mu) / sigma)) * (0.45 if j < len(ACTORS) else 0.30)
        for j, (x, mu, sigma) in enumerate(zip(raw, center, sd, strict=True))
    )


def shapes(width):
    return dict(
        hidden=(HIDDEN, width),
        bias=(HIDDEN,),
        gate=(HIDDEN, width),
        gate_bias=(HIDDEN,),
        output=(STAGES, HIDDEN),
        skip=(STAGES, width),
        intercept=(STAGES,),
        slope=(STAGES,),
    )


def validate(model):
    tag = model["tag"]
    width = len(names(tag))
    dims = shapes(width)
    require(
        model["plan"] == PLAN
        and model["base"] == domain.SEAL
        and model["execution_allowed"] is False
        and model["factory"] == ladder.FACTORY
        and tuple(model["columns"]) == names(tag)
        and model["latest_available"] <= model["cutoff"] <= domain.FINAL
        and model["fit_n"] == sum(model["domains"].values())
        and tuple(model["seeds"]) == SEEDS,
        "Wrong demand model or calendar",
    )
    for k, n in (("primary", len(multihead.COLUMNS)), ("extra", width - CORE)):
        x = model[k]
        require(
            len(x["center"]) == len(x["scale"]) == n
            and all(math.isfinite(v) for v in x["center"])
            and all(math.isfinite(v) and v > 0 for v in x["scale"]),
            "Invalid demand input scale",
        )
    for member, seed in zip(model["members"], SEEDS, strict=True):
        p = member["parameters"]
        require(
            member["seed"] == seed
            and set(p) == set(dims)
            and [t["epoch"] for t in member["training"]] == [1, 4, 8, 16, 28]
            and all(
                math.isfinite(t["loss"])
                and t["loss"] > 0
                and math.isfinite(t["peak_gradient"])
                and t["peak_gradient"] >= 0
                for t in member["training"]
            ),
            "Bad network checkpoint",
        )
        for name, shape in dims.items():
            val = p[name]
            rows = [val] if len(shape) == 1 else val
            require(
                len(val) == shape[0]
                and all(
                    len(row) == shape[-1]
                    and all(type(v) in (float, int) and math.isfinite(v) for v in row)
                    for row in rows
                ),
                "Bad network matrix",
            )
    return model


def project(p, z):
    def dot(v, u):
        return math.fsum(a * b for a, b in zip(v, u, strict=True))

    h = [
        math.tanh(dot(a, z) + b) * (1 + GATE * math.tanh(dot(c, z) + d))
        for a, b, c, d in zip(p["hidden"], p["bias"], p["gate"], p["gate_bias"], strict=True)
    ]
    return tuple(
        (b + dot(skip, z) + dot(w, h), slope - 1)
        for w, skip, b, slope in zip(p["output"], p["skip"], p["intercept"], p["slope"], strict=True)
    )


def components(model, x, raw):
    require(
        x["t0"] >= model["cutoff"] and not x["graduated_60s"] and not x["no_entry"],
        "Ineligible or historical observation",
    )
    require(all(math.isfinite(v) for v in raw), "Missing demand input")
    extra = extra_normalized(raw, model["extra"]["center"], model["extra"]["scale"])
    z = multihead.features(x, model["primary"]) + extra
    return [project(m["parameters"], z) for m in model["members"]]


def rates(x, amount, heads):
    barriers = ladder.barriers(x, amount)
    rows = []
    for head in heads:
        result = []
        p = 1.0
        for (bias, slope), b in zip(head, barriers, strict=True):
            p *= logistic(bias + slope * b)
            result.append(p)
        rows.append(result)
    values = [math.fsum(col) / len(rows) for col in zip(*rows, strict=True)]
    require(
        len(rows) == len(SEEDS)
        and len(values) == STAGES
        and all(0 < v <= 1 for v in values)
        and sorted(values, reverse=True) == values,
        "Inconsistent demand probabilities",
    )
    return dict(zip(LEVELS, values, strict=True)), rows


def combine(pulse, plain):
    return {k: (pulse[k] + plain[k]) / 2 for k in LEVELS}


def release(root=None):
    folder = BASE if root is None else Path(root).resolve()
    require(folder != BASE or SEAL, "Demand study not released")
    lock = read(folder / "seal.json", SEAL if folder == BASE else None)
    require(lock["plan"] == PLAN and lock["execution_allowed"] is False, "Unknown study")
    return folder, lock


def report(root=None):
    folder, meta = release(root)
    return read(folder / "report.json", meta["report"])


def load(tag=None, *, root=None):
    design()
    folder, meta = release(root)
    choice = tag or meta["candidate"]
    require(choice in (*TAGS, "vote"), "No such demand model")
    trained = "pulse" if choice == "vote" else choice
    pin = meta["files"][f"fits/{trained}/model.json"]
    model = validate(read(folder / "fits" / trained / "model.json", pin))
    require(
        model["tag"] == trained and model["cutoff"] == domain.FINAL and model["fit_n"] == 22923,
        "Incomplete latest fit",
    )
    return dict(
        model=model,
        pin=pin,
        method=choice,
        plain=multihead.load("plain") if choice == "vote" else None,
        accepted=meta["selected"] == choice,
    )


def forecast(prefix, bundle, *, amounts=ladder.SIZES):
    boundary(prefix)
    x = market_inputs(prefix)
    state = entry_model.state(prefix)
    model = bundle["model"]
    method = bundle["method"]
    require(
        sha256(encode(model, pretty=True)).hexdigest() == bundle["pin"]
        and ("pulse" if method == "vote" else method) == model["tag"]
        and x["t0"] >= model["cutoff"],
        "Changed model or unavailable observation",
    )
    require(
        0 < len(amounts) == len(set(amounts)) <= len(ladder.SIZES), "Specify distinct registered sizes"
    )
    for size in amounts:
        ladder.check_size(size)
    result = dict(
        jetton=x["jetton"],
        t0=x["t0"],
        decision=iso(x["t0"] + 60),
        method=method,
        accepted=bundle["accepted"],
        model_sha256=bundle["pin"],
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        training_cutoff=iso(model["cutoff"]),
        age_entry=65,
        age_exit=245,
        cost_nanoton=ladder.COST,
        fit_n=model["fit_n"],
        execution_allowed=False,
        verified_on_chain=False,
        amounts=[],
    )
    if not curve.eligible(state, ladder.SIZES[0]):
        return dict(result, status="unavailable")
    tape = second_data.ticks(
        prefix["launch"], [dict(e, age_seconds=e["event_utc"] - x["t0"]) for e in prefix["events"]]
    )
    second_data.check(tape, x)
    raw = extra_values(model["tag"], tape, x)
    heads = components(model, x, raw)
    if method == "vote":
        base = bundle["plain"]
        require(base["model"]["tag"] == "plain", "Wrong vote comparator")
        other = multihead.forecast(prefix, base, amounts=amounts)
        result["plain_sha256"] = base["pin"]
    for i, amt in enumerate(amounts):
        ok = curve.eligible(state, amt)
        rates_ = None
        if ok:
            rates_, _ = rates(x, amt, heads)
            if method == "vote":
                rates_ = combine(rates_, other["amounts"][i]["probabilities"])
        result["amounts"].append(dict(amount_nanoton=amt, eligible=ok, probabilities=rates_))
    return dict(result, status="ok")
