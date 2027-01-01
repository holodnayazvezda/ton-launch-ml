"""Current-curve entry quote distribution from an observed first minute.

This module is stdlib-only. It does not model transaction inclusion, routing,
latency or a subsequent sale. A price cap refers to the buy itself.
"""

from __future__ import annotations

import gzip
import json
import math
from fractions import Fraction
from hashlib import sha256

from . import price as old
from . import price_limits as lim
from . import scenario_curve as c
from .core import HOME, TON, iso, read, require
from .market import FACTORY, FULL, market_inputs
from .serving import boundary

BASE = HOME / "entry"
PLAN = "222bce438a68fc48fe4a2535b730b417b8f23d387caf98d3733fac4f5357e183"
SUMMARY = "2d20fc90b98baf148869567f47cfb8ce0f010f1d3f54852bd75748f0953ae25e"
CAPS = (200, 500, 1000)
REFERENCE = TON // 10
LIMIT = 36_000_000


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["state_sha256"] == c.TAPE_SHA
        and tuple(spec["caps_bps"]) == CAPS
        and spec["stake_nanoton"] == TON
        and spec["timing"] == [60, 65],
        "Entry study changed",
    )
    return spec


def minute(s):
    """Select pre-decision fields even when given a historical label record."""
    return {k: s[k] for k in ("parameters", "r60", "s60", "graduated_60s")}


def state(prefix):
    """Call only after validation by market_inputs (see forecast)."""
    last = prefix["events"][-1] if prefix["events"] else {}
    return {
        "parameters": prefix["launch"]["parameters"],
        "r60": last.get("raised_funds_nanoton", 0),
        "s60": last.get("circulating_supply_raw", 0),
        "graduated_60s": int(bool(last.get("graduated", False))),
    }


def project(alpha, x, y, num, den):
    """Map a historical relative reserve move to one integer trade on this curve.

    Missing historical states are a separate absorbing outcome. A hypothetical
    seller cannot return more than all circulating tokens. This is a forecast
    construction, not an assertion that the historical orders would execute.
    """
    if num == 0:
        return None
    if num == den:
        return x, y
    if num > den:
        after_y = y * num // den
        return (x * y + after_y - 1) // after_y, after_y
    after_x = min(alpha, x * den // num)
    return after_x, (x * y + after_x - 1) // after_x


def units(p, reserves, credit):
    """Integer ordinary buy, rejecting the reserved post-migration region."""
    if reserves is None:
        return 0
    x, y = reserves
    result = x * credit // (y + credit)
    if (
        x - result <= p["alpha"] - p["on_sell_supply"]
        or y - p["beta"] + credit >= p["raising_funds"]
    ):
        return 0
    return result


def context(s, size, caps):
    """Exact minimum quantity per cap, compared to marginal price just before 60."""
    p = s["parameters"]
    x, y = p["alpha"] - s["s60"], p["beta"] + s["r60"]
    offered = c.eligible(s, size)
    floor = lim.entry_floor(lim.limit_row(s), size)
    credit = size * 10000 // (10000 + p["base_fee_bps"])
    now = units(p, (x, y), credit) if offered else 0
    out = []
    for num, den in caps:
        blocked = lim.below(floor, num, den)
        needed = (size * x * den + num * y - 1) // (num * y)
        now_yes = now >= needed
        require(not now_yes or not blocked, "Quote below the physical floor")
        out.append((needed, now_yes, blocked))
    return offered, x, y, credit, out


def weights(model, features):
    """Per-atom weights with a common, smoothed historical prior.

    A leaf holds counts of identical outcomes, not individual addresses.
    The prior includes all mature training cases, not just one tree's leaf.
    """
    z = old.inputs(features)
    count = len(model["trees"])
    pseudo = model["pseudo"]
    w = [0.0] * len(model["atoms"])
    global_mass = 0.0
    for tree in model["trees"]:
        hist = old.leaf(tree, z)
        scale = 1.0 / (count * (sum(hist[1::2]) + pseudo))
        global_mass += pseudo * scale
        for k in range(0, len(hist), 2):
            w[hist[k]] += scale * hist[k + 1]
    correction = global_mass / (model["fit_n"] + 1)
    for i, atom in enumerate(model["atoms"]):
        w[i] += correction * atom[4]
    require(abs(math.fsum(w) + correction - 1) < 1e-10, "Invalid movement distribution")
    return w, correction * 0.5


def probability(w, bias, mask):
    result = math.fsum(val for val, yes in zip(w, mask, strict=True) if yes) + bias
    require(0 <= result <= 1, "Invalid entry probability")
    return result


def unchanged(model, distribution):
    return probability(*distribution, (num == den for num, den, *_ in model["atoms"]))


def evaluate(model, distribution, s, size, caps, *, diagnose=False):
    """Use only the current minute and the estimated movement distribution.

    The two ablations are only defined for 1 TON at the registered caps.
    """
    if diagnose:
        require(
            size == TON and caps == tuple((10000 + b, 10000) for b in CAPS),
            "Bad ablation",
        )
    offered, x, y, credit, queries = context(s, size, caps)
    atoms = model["atoms"]
    p = s["parameters"]
    quotes, other_fee = [], []
    if offered and any(not blocked for _, _, blocked in queries):
        for num, den, fee, _, _ in atoms:
            reserves = project(p["alpha"], x, y, num, den)
            quotes.append(units(p, reserves, credit))
            if diagnose:
                other_fee.append(units(p, reserves, size * 10000 // (10000 + fee)))
    results = []
    for j, (needed, now, blocked) in enumerate(queries):
        possible = offered and not blocked

        def rate(which, *, possible=possible):
            return probability(*distribution, which) if possible else 0.0

        data = {
            "amount_nanoton": size,
            "eligible": offered,
            "p_entry_at_or_below_cap": rate(q >= needed for q in quotes)
            if offered
            else None,
            "current_within_cap": now if offered else None,
            "below_minimum": blocked if offered else None,
            "stress_only": size > TON,
        }
        if diagnose:
            data.update(
                historical_cap=rate(a[3] & (1 << j) for a in atoms),
                historical_fee=rate(q >= needed for q in other_fee),
            )
        elif possible:
            n = sum(a[4] for a, q in zip(atoms, quotes, strict=True) if q >= needed)
            data.update(
                historical_moves_passing=n,
                thin=min(n, model["fit_n"] - n) < 25,
            )
        results.append(data)
    return results


def validate(model):
    recipe = design()["learner"]
    n = model["fit_n"]
    atoms = model["atoms"]
    require(
        model["plan"] == PLAN
        and model["factory"] == FACTORY
        and model["features"] == list(FULL)
        and model["cutoff"] == old.CUTOFF
        and model["latest_label"] <= old.CUTOFF
        and not model["execution_allowed"]
        and model["pseudo"] == recipe["prior_equivalent_cases"]
        and len(model["trees"]) == recipe["trees"]
        and n == 14315 == len(set(model["jettons"])) == len(model["jettons"])
        and 0 < len(atoms) <= n
        and sum(a[4] for a in atoms) == n,
        "Wrong entry model or population",
    )
    for num, den, fee, mask, total in atoms:
        require(
            all(type(k) is int for k in (num, den, fee, mask, total))
            and num >= 0
            and den > 0
            and 0 <= fee < 10000
            and mask in (0, 4, 6, 7)
            and total > 0,
            "Bad reserve movement",
        )
    for tree in model["trees"]:
        reach = {0}
        total = 0
        for i, node in enumerate(tree):
            require(i in reach and len(node) in (1, 4), "Bad entry tree")
            if len(node) == 1:
                hist = node[0]
                require(
                    len(hist) % 2 == 0
                    and all(type(k) is int for k in hist)
                    and all(0 <= k < len(atoms) for k in hist[::2])
                    and all(k > 0 for k in hist[1::2]),
                    "Invalid atom count",
                )
                total += sum(hist[1::2])
            else:
                col, threshold, left, right = node
                require(
                    type(col) is int
                    and 0 <= col < len(FULL)
                    and math.isfinite(threshold)
                    and i < left < right < len(tree)
                    and left not in reach
                    and right not in reach,
                    "Bad entry split",
                )
                reach.update((left, right))
        require(total == n - n // 2, "Wrong estimation half")
    return model


def _read_model(path, model_sha):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= LIMIT,
        "Invalid entry archive",
    )
    with gzip.open(path, "rb") as f:
        blob = f.read(LIMIT + 1)
    require(
        len(blob) <= LIMIT and sha256(blob).hexdigest() == model_sha,
        "Damaged entry archive",
    )
    return validate(json.loads(blob))


def load():
    require(SUMMARY, "No released entry study")
    summary = read(BASE / "summary.json", SUMMARY)
    require(
        summary["plan"] == PLAN and summary["approved"], "Entry experiment not released"
    )
    sha = summary["release"]["model_sha256"]
    return _read_model(BASE / "model.json.gz", sha), sha


def forecast(
    prefix, model, sha, *, amounts=(TON,), limit_bps=500, cap_ton=None, decimals=None
):
    """A quote-cap forecast only. Absolute caps are TON per million displayed units."""
    boundary(prefix)
    features = market_inputs(prefix)
    require(
        features["t0"] >= model["cutoff"]
        and features["jetton"] not in model["jettons"]
        and model["plan"] == PLAN,
        "Outside training history only",
    )
    require(
        0 < len(amounts) <= 12
        and all(type(k) is int and c.MIN_SIZE <= k <= c.MAX_SIZE for k in amounts)
        and len(set(amounts)) == len(amounts),
        "Use distinct sizes from 0.01 to 25 TON",
    )
    require(
        type(limit_bps) is int
        and 0 <= limit_bps <= 100000
        and (decimals is None or type(decimals) is int and 0 <= decimals <= 30)
        and (
            cap_ton is None
            or type(cap_ton) is Fraction
            and cap_ton > 0
            and decimals is not None
        ),
        "Absolute prices need positive Fraction and verified decimals",
    )
    ratio = (
        cap_ton / old.spot_fraction(prefix, decimals)
        if cap_ton is not None
        else Fraction(10000 + limit_bps, 10000)
    )
    try:
        scaled = float(ratio)
    except OverflowError as exc:
        raise ValueError("Invalid quote cap") from exc
    require(math.isfinite(scaled) and scaled > 0, "Invalid quote cap")
    s = state(prefix)
    out = {
        "jetton": features["jetton"],
        "model_sha256": sha,
        "fit_n": model["fit_n"],
        "training_cutoff": iso(model["cutoff"]),
        "execution_allowed": False,
        "verified_on_chain": False,
        "availability_at_decision_verified": False,
        "basis": "hypothetical_buy_quote_with_base_fee_before_fixed_overhead",
        "entry_seconds": 65,
        "cap_ratio": scaled,
        "base_fee_bps": s["parameters"]["base_fee_bps"],
        "amounts": [],
    }
    if not c.eligible(s, REFERENCE):
        return dict(out, status="unavailable", reason="reference_stake_blocked")
    distribution = weights(model, features)
    flat = unchanged(model, distribution)
    out.update(status="ok", p_unchanged=flat)
    for size in amounts:
        result = evaluate(
            model, distribution, s, size, ((ratio.numerator, ratio.denominator),)
        )[0]
        result.update(
            p_unchanged=flat,
            validated_grid=size == TON
            and any(ratio == Fraction(10000 + b, 10000) for b in CAPS),
        )
        out["amounts"].append(result)
    return out


def verify():
    from .entry_score import verify as check

    return check()


if __name__ == "__main__":
    print(json.dumps(verify()["metrics"]["pooled"], indent=2))
