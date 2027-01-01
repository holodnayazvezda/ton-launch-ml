"""Calibrate the finite +20% outcome of the frozen R1 early-exit model."""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import trigger_net as base
from .core import END, HOME, digest, read, require

PLAN = "748121b4a85846b4477fd8fa80ddfd5a4c1862de88f5566f30a7391fa8313f20"
BASE = HOME / "trigger_calibration"
DAY = 86400
CANDIDATES = ("pooled", "recent", "issuer_balanced")
GOAL = "up20_low"
REF = "tree"
BOUND = math.log(4)
PENALTY = 4
HIT_CLASS = base.v.K - 1
ENDPOINTS = base.v.NAMES


@dataclass(frozen=True)
class Observation:
    key: str
    time: int
    issuer: str
    period: str
    outcome: int
    blocked: bool
    rates: tuple[float, ...]
    low: int | None
    high: int | None

    @property
    def actual(self):
        return base.v.MATRIX[self.outcome]


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["model"] == base.SEAL
        and spec["maturity_seconds"] == END
        and spec["log_odds_bound"] == BOUND
        and spec["penalty"] == PENALTY
        and tuple(spec["clock"]) == base.AGE
        and spec["cap_bps"] == base.CAP
        and tuple(spec["candidates"]) == CANDIDATES
        and spec["execution_allowed"] is False,
        "Changed calibration design",
    )
    return spec


def shifted(hit, finite, offset):
    """The shift acts on odds conditional on a supported, finite exit."""
    require(
        -1e-12 <= hit <= finite + 1e-12
        and -1e-12 <= finite <= 1 + 1e-12
        and math.isfinite(offset)
        and abs(offset) <= BOUND,
        "Invalid offset or finite mass",
    )
    if not offset or hit <= 0 or hit >= finite:
        return hit
    weight = math.exp(offset)
    return finite * (hit * weight) / (finite - hit + hit * weight)


def adjusted(rates, offset, blocked):
    """Move mass from finite non-hit categories, preserving the original refusal and unknown mass."""
    p = tuple(rates)
    require(len(p) == len(ENDPOINTS) and all(0 <= z <= 1 for z in p), "Invalid response endpoints")
    if blocked or not offset:
        return p
    finite = 1 - p[6] - p[7]
    return with_hit(p, shifted(p[2], finite, offset))


def with_hit(p, new_hit):
    """Project a new finite +20% mass onto the unchanged conditional subdistributions."""
    hit = p[2]
    unknown = p[6]
    finite = 1 - unknown - p[7]
    require(
        len(p) == len(ENDPOINTS)
        and all(0 <= v <= 1 for v in p)
        and 0 <= new_hit <= finite
        and hit <= finite + 1e-12,
        "Invalid finite probability",
    )
    if new_hit == hit:
        return tuple(p)
    require(hit < finite, "No supported alternative outcomes")
    other = (finite - new_hit) / (finite - hit)
    result = []
    for i, old in enumerate(p):
        if i >= 6:
            result.append(old)
            continue
        positive = i < 4
        opaque = unknown if i in (1, 3, 5) else 0
        residual = old - opaque - (hit if positive else 0)
        require(residual >= -1e-12, "Invalid marginal distribution")
        value = (new_hit if positive else 0) + opaque + max(0.0, residual) * other
        require(-1e-12 <= value <= 1 + 1e-12, "Invalid adjusted marginal distribution")
        result.append(min(1.0, value))
    return tuple(result)


def calibrate(rows, cutoff):
    """One common UTC snapshot. All inputs are historical archived predictions."""
    from collections import Counter

    spec = design()
    require(type(cutoff) is int and cutoff % DAY == 0, "Expected UTC midnight")
    require(len({x.key for x in rows}) == len(rows), "Repeated observation")
    require(all(x.time + END <= cutoff for x in rows), "Unmatured history")
    active = [x for x in rows if not x.blocked and x.outcome >= 2]
    issuers = Counter(x.issuer for x in active)
    result = {}
    for name in CANDIDATES:
        opts = spec["candidates"][name]
        half_life = opts["half_life_days"]
        history = []
        for x in active:
            hit = x.rates[2]
            complement = 1 - x.rates[6] - x.rates[7] - hit
            if min(hit, complement) <= 0:
                continue
            weight = 1.0
            if half_life is not None:
                weight *= 2 ** (-(cutoff - x.time) / (half_life * DAY))
            if opts["issuer_weight"]:
                weight *= min(1.0, 20 / issuers[x.issuer])
            history.append((hit, complement, x.outcome == HIT_CLASS, weight))
        offset = solve(history)
        result[name] = dict(
            offset=offset,
            records=len(history),
            effective_weight=math.fsum(w for p, q, y, w in history),
            weighted_hits=math.fsum(w for p, q, y, w in history if y),
        )
    return dict(
        cutoff=cutoff,
        latest_available=max((x.time + END for x in rows), default=None),
        rows=len(rows),
        supported=len(active),
        supported_issuers=len(issuers),
        plan=PLAN,
        candidates=result,
        execution_allowed=False,
    )


def solve(history):
    if not history:
        return 0.0
    observed = math.fsum(w for _, _, y, w in history if y)
    lo, hi, value = -BOUND, BOUND, 0.0
    for _ in range(40):
        factor = math.exp(value)
        predicted = [(p * factor / (p * factor + q), w) for p, q, _, w in history]
        gradient = PENALTY * value + math.fsum(p * w for p, w in predicted) - observed
        if abs(gradient) < 1e-10:
            break
        if gradient > 0:
            hi = value
        else:
            lo = value
        if hi - lo < 1e-12:
            return BOUND if hi == BOUND else -BOUND if lo == -BOUND else (hi + lo) / 2
        hessian = PENALTY + math.fsum(w * p * (1 - p) for p, w in predicted)
        step = value - gradient / hessian
        value = step if lo < step < hi else (lo + hi) / 2
    return value


def load(expected=None):
    spec = design()
    path = BASE / "snapshot.json"
    card = read(path, expected)
    require(
        card["plan"] == PLAN
        and card["model"] == base.SEAL
        and card["source"] == spec["input_scores"]
        and card["execution_allowed"] is False
        and card["cutoff"] == base.pn.domain.FINAL
        and card["latest_available"] <= card["cutoff"]
        and set(card["candidates"]) == set(CANDIDATES)
        and all(abs(v["offset"]) <= BOUND for v in card["candidates"].values()),
        "Changed calibration snapshot",
    )
    return card, digest(path)


def project(anchor, card):
    require(
        anchor["version"] == base.SEAL
        and anchor["execution_allowed"] is False
        and anchor["conditional_only"] is True
        and anchor["t0"] >= card["cutoff"]
        and card["plan"] == PLAN
        and anchor["cap_bps"] == base.CAP
        and anchor["status"] in ("ok", "unavailable"),
        "Wrong model, clock or calibration snapshot",
    )
    result = dict(anchor, calibration_cutoff=card["cutoff"])
    if anchor["status"] == "ok":
        p = anchor["probabilities"][REF]
        rates = tuple(p[k] for k in ENDPOINTS)
        result["calibration"] = {
            k: dict(zip(ENDPOINTS, adjusted(rates, v["offset"], anchor["blocked"]), strict=True))
            for k, v in card["candidates"].items()
        }
    else:
        result["calibration"] = None
    return result
