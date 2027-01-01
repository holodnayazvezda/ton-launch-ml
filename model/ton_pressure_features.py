"""Runtime-only stress features. Pure Python, no labels or network."""

from __future__ import annotations

import collections
import math

import ton_sale_features as sf
from tonml.core import TON, require

STAKE = ("100000000", "500000000", "1000000000", "2000000000")


def clip(x, limit=1.0):
    require(math.isfinite(x), "Nonfinite value")
    return min(limit, max(-limit, x))


def frac(n, d):
    return n / d if d > 0 else 0.0


def gross(reserve, virtual_units, units):
    """Static fee-free stress. units can be fractional. This is not a fill."""
    require(reserve > 0 and virtual_units > 0 and units >= 0, "Invalid reserve stress")
    return reserve * (units / (virtual_units + units))


def project(launch, events, forecasts, *, use_owner):
    """Each tuple is (observed purchases, (market, owner) at fill, (market, owner) or None at +15)."""
    t0 = launch["activation_utc"]
    who = sf.tag(launch["request_sender"])
    inventory = collections.Counter()
    params = launch["parameters"]
    supply = raised = 0
    for e in events:
        require(
            0 <= e["event_utc"] - t0 < 15
            and e["account"].upper() == launch["account"].upper()
            and e["side"] in ("buy", "sell"),
            "Data outside signal",
        )
        key = sf.tag(e["trader"])
        inventory[key] = max(
            0, inventory[key] + (1 if e["side"] == "buy" else -1) * e["jetton_raw"]
        )
        supply = e["circulating_supply_raw"]
        raised = e["raised_funds_nanoton"]
    reserve = params["beta"] + raised
    units = params["alpha"] - supply
    require(units > 0 and raised >= 0, "Invalid curve coordinate")
    bag = []
    early = 0.0
    for item, first, current in forecasts:
        require(
            item.owner != who and (current is None) == (item.remaining is None),
            "Eligibility mismatch",
        )
        early += int(current is None) - first[int(use_owner)]
        if current is not None:
            qty = inventory[item.owner]
            require(qty > 0, "Unobserved positive inventory")
            bag.append((qty, current[int(use_owner)], current[0], item.paid))
    held = sum(t[0] for t in bag)
    expected = math.fsum(q * p for q, p, _, _ in bag)
    control = math.fsum(q * p for q, _, p, _ in bag)
    variance = math.fsum(q * q * p * (1 - p) for q, p, _, _ in bag)
    out = gross(reserve, units, expected)
    reference = gross(reserve, units, control)
    fixed = [
        float(bool(bag)),
        math.log1p(len(bag)) / 3,
        frac(expected, held),
        frac(expected, supply),
        max(bag, default=(0, 0, 0, 0), key=lambda a: a[0])[1],
        math.fsum(frac(q * p, expected) ** 2 for q, p, _, _ in bag),
        frac(math.sqrt(variance), held),
        math.log1p(max((t[3] for t in bag), default=0) / TON) / 5,
        math.log1p(out / TON) / 4,
        1 - (units / (units + expected)) ** 2,
        math.log1p(max(raised - out, 0.0) / TON) / 4,
        frac(early, len(forecasts)),
        frac(expected - control, held),
        frac(out - reference, out + reference),
        frac(inventory[who], supply),
    ]
    return [[clip(v) for v in [*fixed, frac(out, out + float(s))]] for s in STAKE]


def logit(p):
    require(type(p) in (float, int) and 0 <= p <= 1, "Not a probability")
    z = max(1e-14, min(1.0 - 1e-14, p))
    return math.log(z) - math.log1p(-z)


def terms(base, tree, signed, possible, refused, severe):
    b = logit(base)
    return (
        1.0,
        clip(logit(tree) - b, 2.0),
        clip(logit(signed) - b, 2.0),
        clip((b - logit(0.02)) / 3),
        clip((logit(possible) - b) / 3),
        clip((logit(refused) - logit(0.10)) / 3),
        clip((logit(severe) - logit(0.01)) / 3),
    )


def adjust(base, variables, coefs):
    require(len(variables) == 23 and 0 < base < 1, "Unsupported residual")
    z = clip(
        math.fsum(a * b for a, b in zip(variables, coefs, strict=True)), math.log(3)
    )
    return 1 / (1 + math.exp(-logit(base) - z))
