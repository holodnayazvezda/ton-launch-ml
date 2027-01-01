"""Joint TON quote forecasts from a first minute. No fitting, transport or orders.

The 16 cells are eight mutually exclusive net outcomes under the entry limit
then the same eight when the limit is missed. All summaries use the same mass.
"""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from . import domain, ladder, multihead, second_data
from . import participants as people
from . import price_joint as joint
from . import pulse_memory as mem
from . import scenario_curve as curve
from .core import END, HOME, TON, digest, encode, iso, read, require
from .market import FACTORY, market_inputs
from .score import compress, logistic
from .serving import boundary

BASE = HOME / "price_net"
PLAN = "acf526ec14f3a470d0f54c93dbc9e3204ede0636a75647f3eae67b974bdf3702"
SEAL = "96687cc75dd16f39acd0926ce1cf8f46da25ac3a5d56ea04cd75f9c44139c2da"
TAGS = ("memory", "plain")
CAP = 500
FEE = 10000
COST = ladder.COST
NAMES = joint.NAMES
HIDDEN = 24
OUTPUTS = 25
SEEDS = (32110, 91127, 62473)
LOCAL = 0.65
GATE = 0.5
MIN_PROB = 1e-12
FLOW = multihead.COLUMNS
EXTRA = (
    "reserve_ton",
    "current_slack_bps",
    "immediate_pass",
    "threshold_move_ton",
    "floor_cap_loss_margin",
    "floor_now_loss_margin",
    "can_lose_under_cap",
    "buy_last5",
    "sell_last5",
    "buy_count_last5",
    "sell_count_last5",
    "recent_largest_move_ratio",
    "recent_fresh_buyers",
    "sell_idle",
)


class Observation(NamedTuple):
    """Only properties already visible in the minute. No exit and no post-minute event."""

    z: tuple
    mask: tuple
    now: bool
    minimum: int


def design():
    doc = read(BASE / "plan.json", PLAN)
    src, opt = doc["inputs"], doc["fit"]
    require(
        doc["schema"] == "ton-price-net-1"
        and doc["execution_allowed"] is False
        and doc["offline_only"] is True
        and doc["clock"] == [60, 65, 245]
        and doc["stake"] == TON
        and doc["cap_bps"] == CAP
        and doc["cost"] == COST
        and doc["purge"] == END
        and doc["legacy_purge"] == 1800
        and tuple(doc["levels"]) == ladder.LEVELS
        and tuple(doc["sizes"]) == ladder.SIZES
        and tuple(doc["outcomes"]) == NAMES
        and tuple(doc["methods"]) == TAGS
        and tuple(doc["base_columns"]) == FLOW
        and tuple(doc["features"]) == EXTRA
        and src["factory"] == FACTORY
        and src["flow"] == domain.SEAL
        and src["curve"] == curve.TAPE_SHA
        and src["seconds"] == second_data.SEAL
        and src["pulse_memory"] == mem.SEAL
        and src["forest"] == joint.SEAL
        and src["forest_fit"] == joint.FIT
        and opt["gate_amplitude"] == GATE
        and opt["local_cap"] == LOCAL
        and tuple(opt["seeds"]) == SEEDS
        and opt["hidden"] == HIDDEN,
        "Unregistered joint neural estimator",
    )
    return doc


def bounds(ctx):
    """Conservative bounds on *marked* net. No assumptions about future order flow.

    A quoted exit requires 0 <= r245+credit < raising and
    0 <= s245+units < on_sell. Looser supply bounds still preserve exclusions.
    """
    a, b, x, y, credit, fee, min_x, max_y, size, eligible, queries = ctx
    minimum, now, blocked = queries[joint.MAIN]
    require(size == TON and eligible and minimum > 0, "No one TON hypothetical entry")
    instant = x * credit // (y + credit)
    limit = min(a - min_x - 1, a * credit // (b + credit))
    require(
        0 < instant <= limit
        and now == (instant >= minimum)
        and minimum == (size * x * FEE + (FEE + CAP) * y - 1) // ((FEE + CAP) * y),
        "Bad cap at the minute boundary",
    )

    def net(u, high=False):
        gross = (max_y - 1) * u // (min_x + 1) if high else (b + credit) * u // a
        return gross * FEE // fee - TON - COST

    mask = []
    for passed, low, high in ((True, minimum, limit), (False, 1, min(limit, minimum - 1))):
        possible = low <= high and not (passed and blocked)
        # When no ordinary entry exists, the missed/unmarked outcome remains possible.
        mask.append(not passed or possible)
        bottom = joint.bucket(net(low))
        top = joint.bucket(net(high, True))
        mask.extend(possible and bottom <= k <= top for k in range(1, 8))
    return tuple(mask), net(minimum), net(instant), instant


def observe(state, tape):
    """Physics at the *end* of [0,60), not the earlier 45-second spot."""
    ctx = joint.o.context(state, TON)
    mask, low_cap, low_now, instant = bounds(ctx)
    x, y, credit = ctx[2:5]
    minimum, now, _ = ctx[-1][joint.MAIN]
    # Continuous single-move approximation only; eligibility is always exact integer arithmetic.
    move = (
        math.sqrt((credit / 2) ** 2 + (FEE + CAP) / FEE * (credit / TON) * y * y) - credit / 2 - y
    ) / TON
    slack = FEE * math.log(instant * y * (FEE + CAP) / (TON * x * FEE))
    latest_sell, peak, prev = -1, 0, -1
    buys, sells, seen, fresh = [], [], set(), set()
    for t, q, who in tape:
        require(
            type(t) is type(q) is type(who) is int and prev <= t < 60 and t >= 0 and q != 0 and who >= 0,
            "Bad minute trade",
        )
        prev = t
        if t >= 45:
            peak = max(peak, abs(q))
        if q > 0:
            if who and t >= 45 and who not in seen:
                fresh.add(who)
            seen.add(who)
            if t >= 55:
                buys.append(q)
        else:
            latest_sell = t
            if t >= 55:
                sells.append(-q)
    vals = (
        y / TON,
        slack,
        int(now),
        move,
        FEE * (low_cap / TON + 0.2),
        FEE * (low_now / TON + 0.2),
        int(mask[1]),
        sum(buys) / TON,
        sum(sells) / TON,
        len(buys),
        len(sells),
        peak / TON / (abs(move) + 0.1),
        len(fresh),
        59 - latest_sell,
    )
    require(len(vals) == len(EXTRA) and all(map(math.isfinite, vals)), "Invalid minute coordinates")
    return Observation(tuple(map(compress, vals)), mask, bool(now), minimum)


def columns(tag):
    require(tag in TAGS, "Unknown joint neural study")
    return (
        *FLOW,
        *("is_" + v for v in domain.LEGACY),
        *EXTRA,
        *(mem.columns("experience") if tag == "memory" else ()),
    )


def features(x, obs, memory, model, source="v31"):
    z = multihead.features(x, model["primary"], source=source)
    mean, sd = model["minute"]["center"], model["minute"]["scale"]
    additions = tuple(
        0.45 * min(6, max(-6, (v - a) / b)) for v, a, b in zip(obs.z, mean, sd, strict=True)
    )
    role = ()
    if model["tag"] == "memory":
        require((memory is None) == (source != "v31"), "Unpaired participant memory")
        role = mem.scale(memory, model)
    return z + additions + role


def shapes(tag):
    width = len(columns(tag))
    return {
        "hidden": (HIDDEN, width),
        "bias": (HIDDEN,),
        "gate": (HIDDEN, width),
        "gate_bias": (HIDDEN,),
        "output": (OUTPUTS, HIDDEN),
        "skip": (OUTPUTS, width),
        "intercept": (OUTPUTS,),
        "slope": (5,),
    }


def validate(model):
    tag = model["tag"]
    dims = shapes(tag)
    require(
        model["plan"] == PLAN
        and model["base"] == domain.SEAL
        and model["factory"] == FACTORY
        and model["offline_only"] is True
        and model["execution_allowed"] is False
        and tuple(model["columns"]) == columns(tag)
        and tuple(model["seeds"]) == SEEDS
        and model["fit_n"] == sum(model["domains"].values())
        and set(model["domains"]) == {"v31", *domain.LEGACY}
        and model["latest_available"] <= model["cutoff"] <= domain.FINAL,
        "Unexpected neural estimator or clock",
    )
    roles = mem.columns("experience") if tag == "memory" else ()
    for k, n in (("primary", len(FLOW)), ("minute", len(EXTRA)), ("extra", len(roles))):
        v = model[k]
        require(
            len(v["center"]) == len(v["scale"]) == n
            and all(math.isfinite(q) for q in v["center"])
            and all(math.isfinite(q) and q > 0 for q in v["scale"]),
            "Invalid scale",
        )
    for m, seed in zip(model["members"], SEEDS, strict=True):
        w = m["parameters"]
        require(
            set(w) == set(dims)
            and m["seed"] == seed
            and [q["epoch"] for q in m["training"]] == [1, 4, 8, 16, 28]
            and all(
                math.isfinite(q["loss"])
                and q["loss"] > 0
                and math.isfinite(q["peak_gradient"])
                and q["peak_gradient"] >= 0
                for q in m["training"]
            ),
            "Bad neural trace",
        )
        for key, shape in dims.items():
            value = w[key]
            rows = [value] if len(shape) == 1 else value
            require(
                len(value) == shape[0]
                and all(
                    len(r) == shape[-1] and all(type(v) in (float, int) and math.isfinite(v) for v in r)
                    for r in rows
                ),
                "Invalid coefficient matrix",
            )
    return model


def project(z, w, barrier):
    """Gated hidden layer. No NumPy dependency for inference."""

    def dot(v, other):
        return math.fsum(a * b for a, b in zip(v, other, strict=True))

    def hidden(key, bias):
        return [math.tanh(dot(z, v) + b) for v, b in zip(w[key], w[bias], strict=True)]

    signals = hidden("hidden", "bias")
    gates = hidden("gate", "gate_bias")
    encoded = [a * (1 + GATE * b) for a, b in zip(signals, gates, strict=True)]
    q = [
        dot(encoded, v) + dot(z, skip) + b
        for v, skip, b in zip(w["output"], w["skip"], w["intercept"], strict=True)
    ]
    for i, (s, d) in enumerate(zip(w["slope"], barrier, strict=True)):
        q[i] += (s - 1) * d
    return q


def sigmoid(v):
    require(math.isfinite(v), "Nonfinite neural output")
    return max(MIN_PROB, min(1 - MIN_PROB, logistic(v)))


def combine(logits, obs):
    """Marginalize P(cap|outcome,x) over every outcome, forcing only proven exclusions."""
    require(len(logits) == OUTPUTS and len(obs.mask) == 16, "Joint head width changed")
    g, p20, p50, p100, p300, missing, loss = map(sigmoid, logits[:7])
    marked = (1 - g) * (1 - missing)
    outcome = [(1 - g) * missing, marked * loss, marked * (1 - loss), g * (1 - p20)]
    v = g * p20
    for p in (p50, p100, p300):
        outcome.append(v * (1 - p))
        v *= p
    outcome.append(v)
    hist = [0.0] * 16
    direction = int(obs.now)
    for k, mass in enumerate(outcome):
        yes, no = obs.mask[k], obs.mask[8 + k]
        if yes and no:
            flip = sigmoid(logits[7 + direction] + LOCAL * logits[9 + 8 * direction + k])
            cap = 1 - flip if obs.now else flip
            hist[k] = mass * cap
            hist[8 + k] = mass * (1 - cap)
        elif yes or no:
            hist[k if yes else 8 + k] = mass
    return joint.normalize(hist)


def predict(model, x, obs, memory):
    require(
        x["t0"] >= model["cutoff"] and not x["no_entry"] and not x["graduated_60s"],
        "Unseen or eligible first minute required",
    )
    z = features(x, obs, memory, model)
    moves = ladder.barriers(x, TON)
    estimates = [combine(project(z, m["parameters"], moves), obs) for m in model["members"]]
    return joint.normalize([math.fsum(cell) for cell in zip(*estimates, strict=True)])


def offsets(model, fee):
    require(type(fee) is int and 0 <= fee < FEE, "Invalid contract fee")
    local = model["offsets"].get(str(fee), (0.0, 0.0, 0.0))
    return tuple(a + b for a, b in zip(model["common"], local, strict=True))


def tilt(hist, theta):
    """Exactly one exponential tilt of the averaged joint law before conditioning."""
    require(len(hist) == 16 and len(theta) == 3 and all(map(math.isfinite, theta)), "Bad adjustment")
    if not any(theta):
        return hist
    gain, loss, cap = map(math.exp, theta)
    return joint.normalize(
        [
            v * (gain if k % 8 >= 4 else loss if k % 8 == 1 else 1) * (cap if k < 8 else 1)
            for k, v in enumerate(hist)
        ]
    )


def summarize(hist):
    require(
        len(hist) == 16
        and abs(math.fsum(hist) - 1) < 1e-12
        and all(math.isfinite(p) and 0 <= p <= 1 for p in hist),
        "Not a joint distribution",
    )
    return dict(hist=list(hist), **joint.summary(hist, 1), marginal=joint.summary(hist, 2)["given"])


def release(root=None):
    folder = BASE if root is None else Path(root).resolve()
    require(folder != BASE or SEAL, "No signed joint neural report")
    meta = read(folder / "seal.json", SEAL if folder == BASE else None)
    require(
        meta["plan"] == PLAN
        and meta["execution_allowed"] is False
        and meta["offline_only"] is True
        and meta["primary"] == "memory"
        and meta["held"] == 9886
        and type(meta["passed"]) is bool,
        "Unregistered joint neural release",
    )
    return folder, meta


def report(root=None):
    folder, meta = release(root)
    card = read(folder / "report.json", meta["report"])
    require(
        card["plan"] == PLAN
        and card["execution_allowed"] is False
        and card["n"] == meta["held"]
        and card["criteria"]["forest"]["passed"] == meta["passed"],
        "Changed release policy",
    )
    return card


def frozen(value):
    if isinstance(value, dict):
        return MappingProxyType({k: frozen(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(frozen, value))
    return value


class Bundle(NamedTuple):
    tag: str
    model: MappingProxyType
    calibration: MappingProxyType
    history: object
    archived: frozenset
    references: MappingProxyType
    passed: bool


def load(tag="memory", *, root=None, history=None, expected=None):
    """Load signed local weights. An optional later ledger requires its explicit SHA-256."""
    design()
    require(tag in TAGS, "Unknown joint net")
    require(
        (history is None and expected is None)
        or (tag == "memory" and history is not None and type(expected) is str and len(expected) == 64),
        "Use a ledger path and its digest together, only with the memory model",
    )
    folder, meta = release(root)
    files = meta["files"]
    relative = tag + ".json"
    record = read(folder / relative, files[relative])
    model = validate(record["model"])
    cal = record["calibration"]
    profile = cal["profile"]
    params = cal["params"]
    require(
        model["tag"] == tag
        and model["fit_n"] == 22923
        and model["cutoff"] == profile["cutoff"] == domain.FINAL
        and profile["n"] == 9886
        and profile["last_label"] <= domain.FINAL
        and record["execution_allowed"] is False
        and record["offline_only"] is True
        and record["history_required"] is (tag == "memory")
        and sorted(map(int, params["offsets"])) == profile["fees"]
        and all(
            len(row) == 3 and all(math.isfinite(v) for v in row)
            for row in (params["common"], *params["offsets"].values())
        ),
        "Wrong training window or UTC calibration",
    )
    masters = read(folder / "masters.json", files["masters.json"])
    require(
        len(masters) == len(set(masters)) == model["fit_n"]
        and all(type(t) is str and len(t) == 64 for t in masters),
        "Partial historical membership",
    )
    refs = {
        "plan": PLAN,
        "release": digest(folder / "seal.json"),
        "model": files[relative],
        "masters": files["masters.json"],
    }
    ledger = None
    if tag == "memory":
        refs["memory"] = mem.SEAL
        if history is None:
            dated = mem.load("experience")
            ledger = dated["history"]
            refs["history"] = dated["history_pin"]
            refs["participants"] = mem.pins(dated)["participants"]
        else:
            from . import pulse_daily

            ledger = pulse_daily.load_history(history, expected=expected)
            require(ledger.pin == expected and ledger.until >= domain.FINAL, "Incorrect UTC ledger")
            refs["history"] = ledger.pin
    return Bundle(
        tag,
        frozen(model),
        frozen(cal),
        ledger,
        frozenset(masters),
        frozen(refs),
        tag == "memory" and meta["passed"],
    )


def pins(bundle):
    return dict(bundle.references)


def history_status(bundle, t0):
    ledger = bundle.history
    if ledger is None:
        return "missing_history"
    if isinstance(ledger, mem.Timeline):
        require(ledger.until == domain.FINAL, "Changed memory horizon")
    else:
        require(ledger.pin == bundle.references["history"], "Changed daily snapshot")
        status = ledger.status(t0)
        if status != "ok":
            return status
    if ledger.until > mem.midnight(t0) or t0 - ledger.until > 2 * mem.DAY:
        return "history_out_of_range"
    return "ok"


def forecast(prefix, bundle):
    """One local prediction after exactly 60 observed seconds, using no wallet or transport."""
    boundary(prefix)
    x = market_inputs(prefix)
    t0 = x["t0"]
    model = bundle.model
    require(
        model["tag"] == bundle.tag and model["cutoff"] == domain.FINAL <= t0,
        "Token predates the network",
    )
    require(
        sha256(x["jetton"].upper().encode()).hexdigest() not in bundle.archived,
        "Historical master cannot be scored as new",
    )
    result = {
        "jetton": x["jetton"],
        "t0": t0,
        "decision": iso(t0 + 60),
        "method": bundle.tag,
        "execution_allowed": False,
        "offline_only": True,
        "verified_on_chain": False,
        "age_entry": 65,
        "age_exit": 245,
        "amount_nanoton": TON,
        "cost_nanoton": COST,
        "cap_bps": CAP,
        "cap_reference_seconds": 60,
        "fit_n": model["fit_n"],
        "training_cutoff": iso(model["cutoff"]),
        "historical_criterion": bundle.passed,
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "model_sha256": bundle.references["model"],
        "history_sha256": bundle.references.get("history"),
        "version": bundle.references["release"],
    }
    state = joint.o.em.state(prefix)
    if not curve.eligible(state, TON) or x["graduated_60s"] or x["no_entry"]:
        return dict(result, status="unavailable", reason="no_quote")
    if mem.midnight(t0) < domain.FINAL:
        return dict(result, status="unavailable", reason="prior_cut_before_model")
    memory = None
    if bundle.tag == "memory":
        status = history_status(bundle, t0)
        if status != "ok":
            return dict(result, status="unavailable", reason=status)
        ledger = bundle.history
        context = ledger.context()
        require(
            context["until"] == ledger.until
            and (context["last_available"] is None or context["last_available"] <= ledger.until),
            "Unclosed prior labels",
        )
        identity = people.interaction(
            dict(prefix["launch"], account=x["jetton"]),
            [dict(e, account=e["account"].upper()) for e in prefix["events"]],
        )
        extra, flags = ledger.describe(identity)
        memory = extra["experience"]
        result["history"] = dict(
            **context,
            age_seconds=t0 - ledger.until,
            stale=ledger.until < mem.midnight(t0),
            issued_ns=getattr(ledger, "issued_ns", None),
        )
        result["support"] = flags
    tape = second_data.ticks(
        prefix["launch"], [dict(e, age_seconds=e["event_utc"] - t0) for e in prefix["events"]]
    )
    second_data.check(tape, x)
    obs = observe(state, tape)
    hist = predict(model, x, obs, memory)
    theta = offsets(bundle.calibration["params"], int(x["base_fee_bps"]))
    probabilities = summarize(tilt(hist, theta))
    return dict(
        result,
        status="ok",
        snapshot_passes=obs.now,
        minimum_raw=obs.minimum,
        blocked=not any(obs.mask[:8]),
        cell_order=list(NAMES),
        calibration_age_seconds=t0 - bundle.calibration["profile"]["cutoff"],
        **probabilities,
    )
