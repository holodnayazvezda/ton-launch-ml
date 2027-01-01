"""Optional, isolated issuer evidence. Never modifies the seven released probabilities."""

from __future__ import annotations

import math
from hashlib import sha256

from tonml.core import require

DAY = 86400
HALF = 7 * DAY
SPAN = 4 * HALF
DELAY = 1025
GRID = tuple(k * math.log(2.0) for k in (-5, -3, -1, 0, 1, 3, 5))
LOG_PRIOR = tuple(math.log(n / 100) for n in (1, 4, 15, 60, 15, 4, 1))
ZERO = (0.0,) * len(GRID)


def identity(address):
    return sha256(address.upper().encode()).hexdigest()


def evidence(cells):
    """One launch contributes at most one full observation, regardless of sizes."""
    usable = [c for c in cells if c is not None]
    require(1 <= len(usable) <= 4, "No eligible price")
    terms = []
    for c in usable:
        y, _, p = c[:3]
        require(
            y in range(7)
            and len(p) == 7
            and p[2] > 0
            and p[3] > 0
            and abs(1 - math.fsum(p)) < 1e-12,
            "Invalid risk evidence",
        )
        if y not in (2, 3):
            continue
        rate = p[2] / (p[2] + p[3])
        terms.append(
            tuple(
                (delta if y == 2 else 0.0) - math.log1p(rate * math.expm1(delta))
                for delta in GRID
            )
        )
    if not terms:
        return ZERO
    return tuple(math.fsum(t) / len(usable) for t in zip(*terms, strict=True))


def shift(total):
    require(
        len(total) == len(GRID) and all(math.isfinite(x) for x in total),
        "Evidence vector",
    )
    if not any(total):
        return 0.0
    posted = [x + y for x, y in zip(LOG_PRIOR, total, strict=True)]
    peak = max(posted)
    weights = [math.exp(x - peak) for x in posted]
    return math.fsum(a * b for a, b in zip(GRID, weights, strict=True)) / math.fsum(
        weights
    )


def update(p, offset):
    require(
        len(p) == 7
        and p[2] > 0
        and p[3] > 0
        and abs(math.fsum(p) - 1) < 1e-12
        and math.isfinite(offset)
        and abs(offset) <= GRID[-1] + 1e-12,
        "Illegal odds adjustment",
    )
    if not offset:
        return list(p)
    mass = p[2] + p[3]
    bad = p[2] * math.exp(offset)
    result = list(p)
    result[2] = mass * bad / (bad + p[3])
    result[3] = mass * p[3] / (bad + p[3])
    require(
        result[2] > 0 and result[3] > 0 and abs(1 - math.fsum(result)) < 1e-12,
        "Risk mass",
    )
    return result


def observation(row):
    severe = sum(1 << j for j, v in enumerate(row.cells) if v and v[0] == 2)
    active = sum(1 << j for j, v in enumerate(row.cells) if v)
    return [row.t0 + DELAY, list(evidence(row.cells)), severe, active]


def lookup(records, now):
    """Use already mature rows, dropping stale ones. No access to future prices."""
    current = [r for r in records if now - SPAN <= r[0] <= now]
    weights = [2.0 ** ((r[0] - now) / HALF) for r in current]
    total = [
        math.fsum(w * r[1][j] for w, r in zip(weights, current, strict=True))
        for j in range(len(GRID))
    ]
    return current, shift(total)


def context(snapshot, sender, t0, profiles, events):
    """Only a snapshot actually issued by the launch can inform a new observation."""
    require(type(t0) is int and t0 > 0 and len(events) == 7, "Observation")
    info = {
        "as_of": snapshot["cutoff"],
        "issued_ns": snapshot["issued_ns"],
        "execution_allowed": False,
        "model_updated": False,
        "max_age_days": 28,
    }
    if t0 * 10**9 < snapshot["issued_ns"]:
        return {**info, "status": "before_snapshot"}
    if t0 > snapshot["cutoff"] + SPAN:
        return {**info, "status": "expired"}
    identity_key = identity(sender)
    records = snapshot["by_author"].get(identity_key, [])
    current, offset = lookup(records, t0)
    if not current:
        return {**info, "status": "no_prior_observations", "launches": 0}
    details = {}
    for j, k in enumerate(snapshot["stakes"]):
        card = profiles[k]
        cell = {
            "eligible": sum(bool(r[3] & (1 << j)) for r in current),
            "severe": sum(bool(r[2] & (1 << j)) for r in current),
        }
        if snapshot["qualified"] and card["status"] == "ok":
            v = [card["events"][x] for x in events]
            cell["research_p_severe"] = update(v, offset)[2]
        details[k] = cell
    return {
        **info,
        "status": "research" if snapshot["qualified"] else "counts_only",
        "launches": len(current),
        "severe_at_any_size": sum(bool(r[2]) for r in current),
        "latest_maturity": max(r[0] for r in current),
        "per_size": details,
    }
