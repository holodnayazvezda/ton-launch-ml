"""Short-horizon continuation estimates with carefully ordered first-minute trades."""

from __future__ import annotations

import math
from hashlib import sha256

from . import domain as u
from . import ladder as m
from . import second_data as seconds
from .core import HOME, TON, encode, iso, read, require
from .market import market_inputs
from .score import compress, logistic
from .serving import boundary

BASE = HOME / "microtime"
PLAN = "7906b305c6a3a6ddeef3c19d058002ead236639b48e75c0db74535dcd542b07d"
LOCK = "1c19b6c4484401c0df082d516e311fd359aa68beeb55479a3d82f5c6397212d8"
TAGS = ("decay", "shapes", "permuted")
CORE = len(u.columns("flow"))
FACTOR = 0.25
CHANNELS = (
    "other_first_buy",
    "other_repeat_buy",
    "other_sell",
    "creator_signed",
    "other_new_accounts",
    "net_other",
    "trade_count",
    "early_buyer_sell",
)
DECAYS = (2, 8, 24)
WEIGHTS = tuple(tuple(2 ** ((s - 59) / h) for s in range(60)) for h in DECAYS)
RECENCY = tuple(2 ** ((s - 59) / 6) for s in range(60))


def design():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["schema"] == "ton-microtime-1"
        and doc["tape"] == seconds.SEAL
        and doc["baseline"] == u.SEAL
        and tuple(doc["hypotheses"]) == TAGS
        and tuple(doc["channels"]) == CHANNELS
        and doc["cost"] == m.COST
        and tuple(doc["amounts"]) == m.SIZES
        and tuple(doc["levels"]) == m.LEVELS
        and doc["clock"] == [60, 65, 245]
        and not doc["execution_allowed"],
        "Unexpected temporal protocol",
    )
    return doc


def channels(tape):
    """Integer decomposition by order. No alias, master key, date, hash or LT used as a quantity."""
    data = [[0] * 60 for _ in CHANNELS]
    seen = set()
    early = set()
    prev = -1
    for t, q, owner in tape:
        require(
            type(t) is type(q) is type(owner) is int and 0 <= t < 60 and t >= prev and q and owner >= 0,
            "Invalid second or side",
        )
        prev = t
        data[6][t] += 1
        if not owner:
            data[3][t] += q
            continue
        data[5][t] += q
        if q > 0:
            data[int(owner in seen)][t] += q
            data[4][t] += int(owner not in seen)
            seen.add(owner)
            if t < 30:
                early.add(owner)
        else:
            data[2][t] -= q
            if owner in early:
                data[7][t] -= q
    return tuple(
        tuple(compress(v / (1 if k in (4, 6) else TON)) for v in column) for k, column in enumerate(data)
    )


def permute(sequence):
    require(len(sequence) == 60, "First minute required")
    shifted = [0.0] * 60
    for t, value in enumerate(sequence):
        b, j = divmod(t, 15)
        shifted[15 * b + (7 * j + 4) % 15] = value
    return shifted


def decays(x):
    for weights in WEIGHTS:
        yield math.fsum(a * b for a, b in zip(x, weights, strict=True))
    yield math.fsum(x[-6:]) - math.fsum(x[-12:-6])


def shapes(x):
    for offset, values in (
        (1, [x[i] - x[i - 1] for i in range(1, 60)]),
        (6, [x[i] - 2 * x[i - 3] + x[i - 6] for i in range(6, 60)]),
    ):
        yield max(map(abs, values))
        yield sum(z > 0 for z in values) / len(values)
        last = next((k for k in range(len(values) - 1, -1, -1) if values[k] != 0), None)
        yield 0.0 if last is None else RECENCY[last + offset] * abs(values[last])


def names(tag):
    require(tag in TAGS, "Unknown time basis")
    cols = (
        tuple(f"half_{t}s" for t in DECAYS) + ("delta6",)
        if tag == "decay"
        else tuple(f"{f}_{k}" for f in ("speed", "curvature") for k in ("max", "positive", "last"))
    )
    return [f"{c}__{name}" for c in CHANNELS for name in cols]


def additions(tag, data):
    if tag == "decay":
        return tuple(v for x in data for v in decays(x))
    require(tag in ("shapes", "permuted"), "Unknown order convention")
    return tuple(v for x in data for v in shapes(x if tag == "shapes" else permute(x)))


def normalized(v, center, scale):
    z = m.normalize(v, center, scale)
    return z[:CORE] + tuple(FACTOR * x for x in z[CORE:])


def validate(model):
    tag = model["tag"]
    cols = names(tag)
    dim = CORE + len(cols)
    require(
        model["plan"] == PLAN
        and model["base"] == u.SEAL
        and model["factor"] == FACTOR
        and model["columns"] == [*u.columns("flow"), *cols]
        and model["factory"] == m.FACTORY
        and model["execution_allowed"] is False
        and model["latest_available"] <= model["cutoff"] <= u.FINAL
        and model["fit_n"] == sum(model["domains"].values())
        and 0 <= model["max_gradient"] <= 0.003
        and min(model["scale"]) > 0
        and tuple(step["level"] for step in model["steps"]) == m.LEVELS
        and set(model["auxiliary"]) == set(u.LEGACY),
        "Wrong sequence model",
    )
    vectors = (
        [model[k] for k in ("center", "scale", "common")]
        + [r["deviation"] for r in model["steps"]]
        + [v["slope"] for v in model["auxiliary"].values()]
    )
    require(
        all(len(row) == dim and all(math.isfinite(z) for z in row) for row in vectors)
        and all(
            math.isfinite(step["intercept"]) and math.isfinite(step["barrier"])
            for step in model["steps"]
        )
        and all(
            len(row["intercept"]) == len(m.LEVELS) and all(math.isfinite(z) for z in row["intercept"])
            for row in model["auxiliary"].values()
        ),
        "Invalid temporal coefficients",
    )
    return model


def probabilities(model, x, vec, size):
    require(
        x["t0"] >= model["cutoff"] and not x["graduated_60s"] and not x["no_entry"], "Ineligible minute"
    )
    m.check_size(size)
    z = normalized(vec, model["center"], model["scale"])
    common = math.fsum(a * b for a, b in zip(z, model["common"], strict=True))
    prob = {}
    mass = 1.0
    for step, delta in zip(model["steps"], m.barriers(x, size), strict=True):
        local = math.fsum(a * b for a, b in zip(z, step["deviation"], strict=True))
        mass *= logistic(step["intercept"] + step["barrier"] * delta + common + local)
        prob[step["level"]] = mass
    return prob


def load(tag):
    design()
    require(LOCK and tag in TAGS, "Missing temporal diagnosis")
    doc = read(BASE / "seal.json", LOCK)
    pin = doc["files"][f"fits/{tag}/model.json"]
    model = validate(read(BASE / "fits" / tag / "model.json", pin))
    require(
        model["tag"] == tag and model["cutoff"] == u.FINAL and model["fit_n"] == 22923,
        "Incomplete temporal projection",
    )
    return model, pin


def vector(prefix, features, tag):
    tape = seconds.ticks(
        prefix["launch"],
        [dict(e, age_seconds=e["event_utc"] - features["t0"]) for e in prefix["events"]],
    )
    seconds.check(tape, features)
    return u.vector(features, u.columns("flow")) + additions(tag, channels(tape))


def forecast(prefix, bundle, *, amounts=m.SIZES):
    boundary(prefix)
    features = market_inputs(prefix)
    model, pin = bundle
    require(
        sha256(encode(model, pretty=True)).hexdigest() == pin
        and features["t0"] >= model["cutoff"]
        and len(amounts) == len(set(amounts)) > 0,
        "Wrong training window or duplicate amount",
    )
    response = dict(
        jetton=features["jetton"],
        t0=features["t0"],
        decision=iso(features["t0"] + 60),
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        version=model["tag"],
        model_sha256=pin,
        fit_n=model["fit_n"],
        execution_allowed=False,
        amounts=[],
    )
    if features["no_entry"] or features["graduated_60s"]:
        return dict(response, status="unavailable")
    from .scenario_curve import decision

    vals = vector(prefix, features, model["tag"])
    for size in amounts:
        m.check_size(size)
        point = decision(prefix, size)
        response["amounts"].append(
            dict(
                amount_nanoton=size,
                eligible=bool(point["eligible"]),
                p=probabilities(model, features, vals, size) if point["eligible"] else None,
            )
        )
    return dict(response, status="ok")
