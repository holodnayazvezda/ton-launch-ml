"""Lightweight offline forecasts at 30 or 60 seconds. No order transport or external IO."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from . import lab_early_features as features
from . import lab_early_memory as people
from . import lab_multisize_fit as fitting
from . import pulse_daily as daily
from . import trigger_net as net
from .core import END, HOME, TON, digest, encode, read, require
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_entry_model"
PLAN = "b4704dd8673b736759ec3ffd3f34b1ffae3df2218774ac5b2cf0b7dfa08639a9"
CUTOFF = net.pn.domain.FINAL
DAY = daily.mem.DAY
WATERMARK = "03c066368f8113e6fde41a7181b1bb4df82fb6c6c1acf4f4a83fc9ae17a84753"
TRAIN = "c2667dd3961724ff36736f039427f518452205f6aeec81608ee16128e767281a"
CONTROL = "7752180c925059c632615200ee4ff3b0351c5e6a48b8715122a39daa0c913b22"
AGE = (30, 60)
CLOCKS = {30: (30, 35, 90, 95, 215), 60: net.AGE}
ARMS = ("market", "participants")
ZERO = (0.0,) * 16
e = features.e
SOURCES = (
    features,
    e,
    e.wire,
    features.strict,
    people,
    people.people,
    people.mem,
    daily,
    daily.storage,
    daily.storage.d,
    net,
    net.v,
    fitting,
)


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["sources"] == {m.__name__: digest(m.__file__) for m in SOURCES}
        and spec["clocks"] == [list(CLOCKS[a]) for a in AGE]
        and spec["cost"] == net.COST
        and spec["stake"] == TON
        and spec["cap_bps"] == net.CAP
        and spec["maturity"] == END
        and spec["cutoff"] == CUTOFF
        and spec["market"] == CONTROL
        and spec["memory"] == TRAIN
        and [t["pin"] for t in spec["ledgers"]] == [people.mem.SEAL, WATERMARK]
        and spec["execution_allowed"] is False
        and spec["network_requests"] == 0
        and net.D == 56
        and tuple(net.COLUMNS) == tuple(features.COLUMNS) + tuple(people.COLUMNS),
        "Unsupported early forecast contract or changed source files",
    )
    return spec


@dataclass(frozen=True)
class Kit:
    version: str
    models: object
    ledgers: tuple
    extension: object = field(default=None, repr=False)


def validate(model, age):
    meta = model["meta"]
    require(
        meta["age"] == age
        and meta["latest"] <= meta["cutoff"] == CUTOFF
        and meta["train_n"] >= meta["n_active"] > meta["hits"] > 0
        and meta["execution_allowed"] is False
        and len(meta["center"]) == len(meta["scale"]) == len(model["signed"]["beta"]) == net.D
        and min(meta["scale"]) > 0
        and tuple(w["seed"] for w in model["nets"]) == net.SEEDS
        and all(
            math.isfinite(x) for x in (*meta["center"], *meta["scale"], *model["signed"]["beta"])
        ),
        "Invalid weights or normalization",
    )


def load(expected, *, history=None, history_sha=None):
    spec = design()
    seal = read(BASE / "seal.json", expected)
    require(
        type(expected) is str
        and len(expected) == 64
        and expected == digest(BASE / "seal.json")
        and seal["plan"] == PLAN
        and seal["code"] == digest(__file__)
        and seal["execution_allowed"] is False
        and [{k: v[k] for k in ("pin", "cutoff", "published_ns")} for v in seal["ledgers"]]
        == spec["ledgers"]
        and (history is None) == (history_sha is None),
        "Unsealed model, wrong participant timeline or missing history hash",
    )
    models = read(BASE / "weights.json", seal["weights"])
    require(set(models) == set(ARMS), "Incomplete early forecast")
    for arm in ARMS:
        require(set(models[arm]) == {str(k) for k in AGE}, "Unexpected time head")
        for age in AGE:
            validate(models[arm][str(age)], age)
    extra = None
    if history is not None:
        require(daily.storage.d.pin(history_sha), "Expected a trusted history SHA-256")
        extra = daily.load_history(Path(history), expected=history_sha)
        require(
            extra.until > spec["ledgers"][-1]["cutoff"] and extra.pin == history_sha,
            "An additional history must be newer than the bundled snapshots",
        )
    return Kit(expected, net.pn.frozen(models), net.pn.frozen(seal["ledgers"]), extra)


@lru_cache(maxsize=2)
def materialize(cut, published, pin, hashed):
    """Only open the particular ledger that predates the launch."""
    path = BASE / ("history-" + str(cut) + ".jsonl.gz")
    raw = unzip(path, 8_000_000)
    require(sha256(raw).hexdigest() == hashed, "Changed historical participant ledger")
    obj = decode(raw)
    require(
        obj["cutoff"] == cut
        and obj["pin"] == pin
        and obj["published_ns"] == published
        and obj["execution_allowed"] is False
        and obj["seen"] == sorted(set(obj["seen"])),
        "Unrecognized participant snapshot",
    )
    state = daily.storage.State(
        cut,
        tuple(daily.storage.d.Mark.parse(row) for row in obj["active"]),
        (),
        frozenset(obj["seen"]),
        tuple(obj["tip"]),
    )
    archive = daily.storage.Archive(({"issued_ns": published},), state, pin)
    snapshot = daily.snapshot(archive)
    require(
        snapshot.context() == obj["context"] and snapshot.context()["last_available"] <= cut,
        "Participant chronology changed",
    )
    return snapshot


def ledger_at(model, t0):
    if model.extension is not None and model.extension.status(t0) == "ok":
        return model.extension
    for v in reversed(model.ledgers):
        if (
            v["cutoff"] <= people.mem.midnight(t0)
            and t0 - v["cutoff"] <= 2 * DAY
            and v["published_ns"] <= t0 * 1_000_000_000
        ):
            state = materialize(v["cutoff"], v["published_ns"], v["pin"], v["hash"])
            require(state.status(t0) == "ok", "Snapshot not yet valid")
            return state
    return None


def estimate(obs, experience, fit):
    """The signed share and the entry outcome distribution have distinct meanings."""
    values = net.row(obs, experience)
    if obs["blocked"]:
        return {"up20_low": 0.0}, 0.0
    z = net.v.r.normalize(values, fit["meta"]["center"], fit["meta"]["scale"])
    members = [net.joint("tree", net.raw("tree", z, params)) for params in fit["nets"]]
    require(len(members) == len(net.SEEDS), "Missing member of a probability ensemble")
    q = net.v.valid([math.fsum(t) / len(members) for t in zip(*members, strict=True)])
    signed = fitting.one_score(fit["signed"], z, 0)
    require(0 <= signed <= 1 and math.isfinite(signed), "Invalid positive cash share")
    return net.v.summarize(q), signed


def observation(payload, age):
    require(type(age) is int and age in AGE, "Only closed 30s or 60s forecasts")
    e.boundary(payload)
    launch, available = e._header(payload)
    require(available in AGE and age <= available, "Cannot extend an incomplete prefix")
    # The digest and every feature depend only on the prefix we actually used.
    prefix = e.truncate(payload, age) if age < available else payload
    obs = features.check_observation(features.project(prefix))
    require(launch["activation_utc"] >= CUTOFF, "Prefix falls inside the training period")
    return launch, prefix, obs


def forecast(payload, model, age=30):
    launch, prefix, obs = observation(payload, age)
    t0 = launch["activation_utc"]
    clock = CLOCKS[age]
    doc = {
        "version": model.version,
        "execution_allowed": False,
        "delivery_verified": False,
        "conditional_payout": True,
        "jetton": launch["account"],
        "t0": t0,
        "age": age,
        "through_utc_exclusive": t0 + age,
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "prefix_schema": prefix["schema"],
        "clock_seconds": list(clock),
        "entry_utc": t0 + clock[1],
        "train_until": CUTOFF,
        "stake_nanoton": TON,
        "cap_bps": net.CAP,
        "pair_cost_nanoton": net.COST,
        "status": "unavailable",
        "visible_now": None,
        "market_probabilities": None,
        "participant_probabilities": None,
        "history_status": "not_used",
        "history_sha256": None,
        "history_until": None,
        "positive_cash_weight_share": None,
        "raw_mark_before_limits": None,
    }
    if obs is None:
        return doc
    doc["visible_now"] = obs["visible"]
    if obs["blocked"]:
        doc.update(
            status="blocked", market_probabilities={"up20_low": 0.0}, raw_mark_before_limits=False
        )
        return doc
    result, _ = estimate(obs, ZERO, model.models["market"][str(age)])
    doc.update(status="ok", market_probabilities=result)
    snapshot = ledger_at(model, t0)
    if snapshot is None:
        doc["history_status"] = "no_valid_snapshot"
        return doc
    identity = people._wire_identity(prefix)
    require(
        identity["t0"] == t0 and identity["jetton"] == doc["jetton"],
        "Inconsistent participant clock or master",
    )
    experience = people._experience(identity, snapshot)[0]
    participant, cash = estimate(obs, experience, model.models["participants"][str(age)])
    doc.update(
        history_status="ok",
        history_sha256=snapshot.pin,
        history_until=snapshot.until,
        participant_probabilities=participant,
        positive_cash_weight_share=cash,
        raw_mark_before_limits=cash > 0.5,
    )
    return doc
