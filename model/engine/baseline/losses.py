"""Local 15-second liquidity stress features. Never submit or simulate a real order."""

from __future__ import annotations

import math
from collections import Counter

from model.engine.baseline.scoring import TERMS
from model.engine.common.artifacts import TON, require

COST = TERMS["cost_nanoton"]
LIMIT = math.log(5.0)
WIDTH = 5 + 6 * 3


def positions(px):
    """Net purchases are proxies for exposure. Transfers are not inferred."""
    launch = px["launch"]
    t = launch["activation_utc"]
    require(px["through_utc_exclusive"] == t + 15, "Bad prefix")
    params = launch["parameters"]
    raw = Counter()
    s = r = last = 0
    for row in px["events"]:
        require(
            t <= row["event_utc"] < t + 15
            and row["account"].upper() == launch["account"].upper()
            and row["transaction_lt"] > last
            and row["side"] in ("buy", "sell")
            and row["jetton_raw"] > 0,
            "Wrong event",
        )
        last = row["transaction_lt"]
        raw[row["trader"].upper()] += row["jetton_raw"] * (
            1 if row["side"] == "buy" else -1
        )
        s = row["circulating_supply_raw"]
        r = row["raised_funds_nanoton"]
    x = params["alpha"] - s
    y = params["beta"] + r
    fee = params["base_fee_bps"]
    require(x > 0 and y > 0 and s >= 0 and r >= 0 and 0 <= fee < 10000, "Invalid curve")
    issuer = max(0, min(s, raw[launch["request_sender"].upper()]))
    largest = min(s, max(0, max(raw.values(), default=0)))
    return x, y, fee, issuer, largest, s


def shock(x, y, fee, amount):
    """Net loss fraction at a static pre-entry curve and after a modeled external sale."""
    credit = amount * 10000 // (10000 + fee)
    received = x * credit // (y + credit)
    require(0 < received < x, "Quote")
    post = x - received

    def after(q):
        require(q >= 0, "Sale amount")
        left = (y + credit) - (y + credit) * q // (post + q)
        gross = left * received // (x + q)
        return (amount + COST - gross * 10000 // (10000 + fee)) / amount

    return after


def stresses(state, amount):
    x, y, fee, issuer, largest, s = state
    base = shock(x, y, fee, amount)
    credit = amount * 10000 // (10000 + fee)
    # Approximate highest pre-entry reserve under the original price guard.
    # This is a feature, not an assertion that trading at the cap is possible.
    scale = 10000 + TERMS["price_cap_bps"]
    needed = (amount * x * 10000 + scale * y - 1) // (scale * y)
    y2 = max(
        y, (math.isqrt(credit * credit + 4 * (x * y * credit // needed)) - credit) // 2
    )
    x2 = (x * y + y2 - 1) // y2
    stress = shock(x2, y2, fee, amount)
    return [base(q) for q in (issuer, largest, s)] + [
        stress(q) for q in (issuer, largest, s + x - x2)
    ]


def features(state, amount, p):
    require(p[2] > 0 and p[3] > 0 and amount > 0, "Unavailable risk")
    terms = [
        1.0,
        math.log(amount / (0.5 * TON)) / 2,
        state[2] / 300,
        max(-2.0, min(2.0, math.log(p[2] / p[3]) / 4)),
        COST / amount * 10,
    ]
    for value in stresses(state, amount):
        terms.extend(
            (float(value >= 0.2), math.tanh((value - 0.2) * 25), min(1.0, value * 2))
        )
    require(len(terms) == WIDTH and all(map(math.isfinite, terms)), "Invalid features")
    return terms


def adjust(p, terms, coef):
    require(
        len(terms) == len(coef) == WIDTH
        and len(p) == 7
        and min(p[2:4]) > 0
        and abs(math.fsum(p) - 1) < 1e-12,
        "Invalid input",
    )
    d = math.fsum(x * w for x, w in zip(terms, coef, strict=True))
    require(math.isfinite(d), "Nonfinite log odds")
    if d == 0:
        return list(p)
    a = p[2] * math.exp(max(-LIMIT, min(LIMIT, d)))
    mass = p[2] + p[3]
    out = list(p)
    out[2] = mass * a / (a + p[3])
    out[3] = mass * p[3] / (a + p[3])
    require(
        out[2] > 0 and out[3] > 0 and abs(math.fsum(out) - 1) < 1e-12, "Invalid mass"
    )
    return out
