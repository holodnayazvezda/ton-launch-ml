"""Final TON inference math. Scalar Python for parity with the offline training tests."""

from __future__ import annotations

import math

from model.engine.common.artifacts import require

SIZES = (100_000_000, 500_000_000, 1_000_000_000, 2_000_000_000)
ADJUSTABLE = (0, 2, 3, 4)
DAY = 86400
RIDGE = 12.0
ARM_A = ("confidence", "flow")
ARM_B = ("compact", "full")
FLOW = (
    "log_volume",
    "external_volume",
    "late_external",
    "late_sell",
    "external_balance",
    "external_held",
    "early_exit_count",
    "issuer_sold",
    "new_late_owners",
    "concentration",
    "net_buyers",
    "tick_count",
    "last_external_age",
    "buy_burst",
    "reserve_motion",
    "retreat",
    "initial_size",
    "market_size",
    "capital_move",
    "two_sided",
    "last_sell",
)


def clip(x, low=-1.0, high=1.0):
    return min(high, max(low, x))


def day_cut(t):
    require(type(t) is int and t > DAY + 60, "Bad clock")
    return ((t - 60) // DAY - 1) * DAY


def features(doc):
    """Measured only on the half-open interval [activation, activation + 15)."""
    launch = doc["launch"]
    issuer = launch["request_sender"].upper()
    master = launch["account"].upper()
    t0 = launch["activation_utc"]
    require(doc["through_utc_exclusive"] == t0 + 15, "Prefix boundary")
    prev_lt = -1
    prev_age = 0
    signed = []
    peak = 0
    holders = {}
    birth = 0
    last_ext = -1
    spent = sold = ext_in = ext_out = late_in = late_out = 0
    issuer_out = issuer_in = 0
    params = launch["parameters"]
    beta = params["beta"]
    peak_orders = [0] * 15
    reserve = 0
    for x in doc["events"]:
        age = x["event_utc"] - t0
        q = x["quote_nanoton"]
        tokens = x["jetton_raw"]
        who = x["trader"].upper()
        buy = x["side"] == "buy"
        require(
            type(q) is type(tokens) is int
            and min(q, tokens) > 0
            and 0 <= prev_age <= age < 15
            and x["side"] in ("buy", "sell")
            and x["account"].upper() == master
            and x["transaction_lt"] > prev_lt,
            "Corrupt event or future input",
        )
        prev_lt = x["transaction_lt"]
        prev_age = age
        reserve = x["raised_funds_nanoton"]
        if not signed:
            birth = reserve
        peak = max(peak, reserve)
        signed.append(q if buy else -q)
        if buy:
            spent += q
        else:
            sold += q
            late_out += (age >= 10) * q
        if who == issuer:
            if buy:
                issuer_in += tokens
            else:
                issuer_out += tokens
            continue
        row = holders.setdefault(who, [0, 0, 0, age])
        if buy:
            peak_orders[age] += 1
            row[0] += q
            row[1] += tokens
            last_ext = age
            ext_in += q
            late_in += (age >= 10) * q
        else:
            row[2] += tokens
            ext_out += q
    owners = [r for r in holders.values() if r[1] > 0]
    n = len(owners)
    held = sum(r[0] * max(r[1] - r[2], 0) / r[1] for r in owners)

    def strength(v):
        return clip(math.log1p(v / 1e9) / 5.0, 0, 2.0)

    x = (
        strength(spent),
        strength(ext_in),
        late_in / (ext_in + 1e9),
        late_out / (sold + spent + 1e9),
        (ext_in - ext_out) / (ext_in + ext_out + 1e9),
        held / (ext_in + 1e9),
        sum(r[2] > 0 for r in owners) / (n + 1),
        min(issuer_out / max(issuer_in, 1), 1.0),
        sum(r[3] >= 10 for r in owners) / (n + 1),
        sum((r[0] / (ext_in + 1e9)) ** 2 for r in owners),
        n / (n + 4),
        len(signed) / (len(signed) + 6),
        (14 - last_ext) / 15,
        max(peak_orders) / (sum(peak_orders) + 1),
        clip((reserve - birth) * 10 / beta),
        clip((peak - reserve) * 20 / beta),
        strength(launch["initial_buy_nanoton"]),
        strength(reserve),
        clip(reserve / params["raising_funds"], 0, 1),
        float(sold > 0 and spent > 0),
        float(bool(signed and signed[-1] < 0)),
    )
    require(
        len(x) == len(FLOW) and all(math.isfinite(v) and abs(v) <= 2 for v in x),
        "Non-finite input",
    )
    return x


def gain_features(p, amount, x, arm):
    require(arm in ARM_A and 0 < p < 1 and amount in SIZES, "Gain input")
    a = (
        1.0,
        clip(math.log(p / (1.0 - p)) / 4.0, -2, 2),
        clip((p - 0.10) / 0.4, 0.0, 1.0),
        math.log(amount / 500_000_000) / 2,
    )
    return a if arm == "confidence" else a + x


def risk_features(v, amount, x, arm):
    require(
        arm in ARM_B
        and amount in SIZES
        and len(v) == 7
        and all(math.isfinite(p) and p > 0 for p in v[:5]),
        "Risk input",
    )
    a = (
        1.0,
        math.log(amount / 500_000_000) / 2,
        *(clip(math.log(v[i] / v[3]) / 4.0, -2.0, 2.0) for i in (0, 2, 4)),
    )
    return a if arm == "compact" else a + x


def dot(a, b):
    require(len(a) == len(b), "Parameter dimension")
    value = math.fsum(u * v for u, v in zip(a, b, strict=True))
    require(math.isfinite(value), "Non-finite model")
    return value


def gain_delta(x, w):
    return clip(dot(x, w), -math.log(2), math.log(2))


def adjusted_gain(g, x, weights):
    delta = gain_delta(x, weights)
    return g if delta == 0 else g / (g + (1 - g) * math.exp(-delta))


def validate(v):
    require(
        len(v) == 7
        and all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1 for p in v)
        and abs(math.fsum(v) - 1) < 2e-12
        and all(v[i] > 0 for i in ADJUSTABLE),
        "Invalid event mass",
    )


def adjusted_risk(v, x, weights):
    """Never modify the unsupported, nominal or robust +20 probabilities."""
    validate(v)
    require(len(weights) == 4, "Expected four conditional offsets")
    shifts = [clip(dot(x, w), -math.log(3), math.log(3)) for w in weights]
    if max(shifts) == min(shifts):
        return list(v)
    scaled = [v[j] * math.exp(s) for j, s in zip(ADJUSTABLE, shifts, strict=True)]
    mass = math.fsum(v[j] for j in ADJUSTABLE)
    out = list(v)
    for j, p in zip(ADJUSTABLE, scaled, strict=True):
        out[j] = mass * p / math.fsum(scaled)
    validate(out)
    return out
