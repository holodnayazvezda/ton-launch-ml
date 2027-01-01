"""Direct and two-stage linear models for the rare finite +20% endpoint."""

from __future__ import annotations

import math
from hashlib import sha256

from . import trigger_calibration as c
from .core import HOME, digest, encode, read, require

PLAN = "908360d8ade0142169e5866f1016e57b9178d960e5aaf90b572e0d63a0405f51"
BASE = HOME / "trigger_hurdle"
CANDIDATES = ("ridge_direct", "ridge_hurdle", "ridge_blend")
TAGS = (c.REF, *CANDIDATES)
HEADS = ("direct", "upper", "given_upper")
MODEL = c.base


def design():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["maturity_seconds"] == c.END
        and doc["model"] == MODEL.SEAL
        and doc["input_scores"] == c.design()["input_scores"]
        and doc["c"] == 0.1
        and tuple(doc["candidates"]) == CANDIDATES
        and doc["execution_allowed"] is False,
        "Unexpected rare-hit study",
    )
    return doc


def estimates(raw, p, blocked, fit):
    if blocked:
        return {tag: tuple(p) for tag in CANDIDATES}
    x = MODEL.v.r.normalize(raw, fit["center"], fit["scale"])
    heads = []
    for name in HEADS:
        head = fit["heads"][name]
        z = math.fsum(a * b for a, b in zip(head["beta"], x, strict=True)) + head["intercept"]
        heads.append(MODEL.sigmoid(z))
    finite = max(0.0, 1.0 - p[6] - p[7])
    direct, upper, given = heads
    result = (finite * direct, finite * upper * given, (finite * upper * given + p[2]) / 2)
    if finite == 0:
        return {tag: tuple(p) for tag in CANDIDATES}
    return {tag: c.with_hit(p, x) for tag, x in zip(CANDIDATES, result, strict=True)}


def load():
    design()
    info = read(BASE / "seal.json")
    require(
        info["plan"] == PLAN and info["baseline"] == MODEL.SEAL and info["execution_allowed"] is False,
        "Unexpected model publication",
    )
    final = read(BASE / "model.json", info["model"])
    require(
        final["cutoff"] == MODEL.pn.domain.FINAL
        and final["latest"] <= final["cutoff"]
        and final["n"] == 14315
        and final["plan"] == PLAN
        and final["execution_allowed"] is False
        and len(final["center"]) == len(final["scale"]) == MODEL.D
        and min(final["scale"]) > 0
        and set(final["heads"]) == set(HEADS)
        and all(len(h["beta"]) == MODEL.D for h in final["heads"].values()),
        "Invalid model weights",
    )
    return final, digest(BASE / "seal.json")


def forecast(prefix, fit, bundle, *, anchor=None):
    anchor = MODEL.forecast(prefix, bundle) if anchor is None else anchor
    require(
        anchor["version"] == MODEL.SEAL
        and anchor["execution_allowed"] is False
        and anchor["prefix_sha256"] == sha256(encode(prefix)).hexdigest()
        and anchor["t0"] >= fit["cutoff"]
        and fit["plan"] == PLAN,
        "Changed parent forecasts or clock",
    )
    out = dict(
        jetton=anchor["jetton"],
        t0=anchor["t0"],
        prefix_sha256=anchor["prefix_sha256"],
        status=anchor["status"],
        execution_allowed=False,
        conditional_only=True,
        estimates=None,
    )
    if anchor["status"] != "ok":
        return dict(out, reason=anchor["reason"])
    pn = MODEL.pn
    ref = bundle["reference"]
    ident = pn.people.interaction(
        dict(prefix["launch"], account=anchor["jetton"]),
        [dict(e, account=e["account"].upper()) for e in prefix["events"]],
    )
    mem, _ = ref.history.describe(ident)
    obs = MODEL.v.r.before(MODEL.v.market_inputs(prefix), MODEL.v.r.entry_model.state(prefix))
    require(obs["blocked"] == anchor["blocked"], "Tradeability differs")
    raw = MODEL.row(obs, mem["experience"])
    rates = tuple(anchor["probabilities"][c.REF][k] for k in c.ENDPOINTS)
    out["estimates"] = {
        k: dict(zip(c.ENDPOINTS, p, strict=True))
        for k, p in estimates(raw, rates, obs["blocked"], fit).items()
    }
    return out
