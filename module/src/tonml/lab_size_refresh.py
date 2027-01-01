"""An immutable daily refit; inference and release checks use the standard library only."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from . import lab_amount_model as m
from .core import END, HOME, digest, read, require, utc

BASE = HOME / "lab_size_refresh"
PLAN = "83ec6603e9c15a860c03679059567e9124b9bb3ab6ce81ce7a0aedb9228c1269"
PARENT = "aaa049cbc090a1571d0d4e1ce3da432fc750b59ba0c5f9d02eb542e5a50704a5"
DAILY = "d51ae20608d825f55ab84c45ad4b4a9298f598ec72fc05abba64b6db3d05750a"
SOURCE = "561b45df8a567548283ec53a33970041f560f9f1a8cacfece6309463deb027fc"
DAY = 86_400
CUT = utc("2026-12-29")
AFTER = CUT + DAY + 60
NS = 1_000_000_000
TRAIN_SIZE = 14_481
CODE = (m, m.api, m.m, m.api.net, m.api.fitting)


@dataclass(frozen=True)
class Release:
    current: m.Kit
    parent: m.Kit
    issued_ns: int


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["execution_allowed"] is spec["delivery_verified"] is False
        and spec["network_requests"] == 0
        and spec["parent"] == PARENT
        and spec["source_seal"] == SOURCE
        and spec["daily_seal"] == DAILY
        and all(spec["modules"][f.__name__] == digest(f.__file__) for f in CODE)
        and spec["algorithm"] == m.design()["algorithm"]
        and spec["history"] == m.m.design()["ledgers"]
        and spec["decision_age"] == m.AGE == 30
        and tuple(spec["clock"]) == m.CLOCK
        and tuple(spec["stakes"]) == m.api.AMOUNTS
        and spec["delay"] == DAY
        and spec["activation_buffer"] == 60
        and spec["cutoff"] == CUT == m.m.CUTOFF + DAY
        and spec["effective"] == AFTER
        and spec["maturity_age"] == END
        and spec["previous_support"] + spec["expected_mature"] == TRAIN_SIZE
        and spec["created_ns"] < AFTER * NS,
        "Expected the original daily refit",
    )
    return spec


def usable(t0, issued_ns):
    return (
        type(t0) is int
        and type(issued_ns) is int
        and issued_ns > 0
        and t0 >= AFTER
        and t0 * NS >= issued_ns
    )


def shape(data, parent):
    """Match every learned array and nested output shape to the prior architecture."""
    if hasattr(parent, "items"):
        require(isinstance(data, dict) and set(data) == set(parent), "Wrong model fields")
        for key, value in parent.items():
            shape(data[key], value)
    elif isinstance(parent, (tuple, list)):
        require(isinstance(data, list) and len(data) == len(parent), "Wrong model dimension")
        for left, right in zip(data, parent, strict=True):
            shape(left, right)
    elif type(parent) in (float, int):
        require(type(data) in (float, int) and math.isfinite(data), "Bad learned parameter")
    else:
        require(type(data) is type(parent), "Unexpected parameter type")


def validate(model, parent, doc):
    shape(model, parent)
    meta = model["common"]
    arms = model["arms"]
    require(
        meta["latest"] == doc["latest"] <= meta["cutoff"] == CUT
        and meta["n"] == doc["n"] == TRAIN_SIZE
        and meta["hash"] == doc["inputs"]
        and meta["execution_allowed"] is False
        and meta["active"] == sum(v["market"]["n"] for v in arms.values())
        and tuple(w["seed"] for w in model["nets"]) == m.api.net.SEEDS,
        "Changed training cohort",
    )
    for group in (meta, *(a[k] for a in arms.values() for k in ("market", "cash"))):
        require(min(group["scale"]) > 0, "Invalid normalizer")


def load(expected, *, history=None, history_sha=None):
    spec = design()
    require(
        type(expected) is str and re.fullmatch(r"[a-f0-9]{64}", expected),
        "Use the trusted refit hash",
    )
    seal = read(BASE / "seal.json", expected)
    doc = read(BASE / "report.json", seal["report"])
    require(
        seal["code"] == digest(__file__)
        and seal["plan"] == doc["plan"] == PLAN
        and seal["execution_allowed"] is doc["execution_allowed"] is False
        and seal["weights"] == doc["weights"]
        and seal["parent"] == doc["parent"] == PARENT
        and doc["cutoff"] == CUT
        and doc["effective"] == AFTER
        and doc["added"] == spec["expected_mature"]
        and type(seal["issued_ns"]) is int
        and spec["created_ns"] <= seal["issued_ns"] < AFTER * NS,
        "Unpublished or late model",
    )
    parent = m.load(PARENT, history=history, history_sha=history_sha)
    data = read(BASE / "weights.json", seal["weights"])
    validate(data, parent.model, doc)
    current = m.Kit(expected, m.api.net.pn.frozen(data), parent.entry)
    return Release(current, parent, seal["issued_ns"])


def forecast(payload, release):
    launch, _ = m.m.e._header(payload)
    t0 = launch["activation_utc"]
    require(usable(t0, release.issued_ns), "This update starts at 2026-12-30 00:01:00 UTC")
    model = release.current
    require(
        model.version != PARENT
        and model.model["common"]["cutoff"] == CUT
        and model.model["common"]["latest"] <= CUT,
        "Unexpected or immature model",
    )
    answer = m.forecast(payload, model)
    require(
        answer["t0"] == t0
        and answer["train_until"] == m.m.CUTOFF
        and answer["execution_allowed"] is answer["delivery_verified"] is False,
        "Forecast contract mismatch",
    )
    # The unmodified parent scorer writes the parent cutoff unconditionally.
    # Return the actual refit's training provenance after checking it above.
    return {
        **answer,
        "train_until": CUT,
        "effective_utc": AFTER,
        "issued_ns": release.issued_ns,
        "staleness_days": (t0 - AFTER) // DAY,
        "parent": PARENT,
    }
