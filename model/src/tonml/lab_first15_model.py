"""Two independent exit targets for a +15s, 1 TON Uranus v3.1 decision. Pure inference."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from hashlib import sha256

from . import lab_entry_model as m
from . import lab_size_refresh as r
from .core import END, HOME, TON, digest, encode, read, require

BASE = HOME / "lab_first15_model"
PLAN = "af2f9b93756ab1a426ee9c7941113e4d8da1dec60c9e59031bab97a303f3182f"
ENTRY = "c1a05fc88852e6b245277aefeeba961632b4eee0450b0e800daefacffdf6faf0"
TARGETS = ("adaptive", "fixed80")
AGE = 15
CLOCK = (15, 20, 75, 80, 200)
CUTS = (m.CUTOFF, r.CUT)
DELAY = 86_460
NS = 1_000_000_000


@dataclass(frozen=True)
class Kit:
    version: str
    issued_ns: int
    models: object
    entry: m.Kit


def design():
    plan = read(BASE / "plan.json", PLAN)
    require(
        plan["execution_allowed"] is plan["delivery_verified"] is False
        and plan["network_requests"] == 0
        and plan["parent_entry"] == ENTRY
        and plan["history"] == m.design()["ledgers"]
        and all(plan["modules"][f.__name__] == digest(f.__file__) for f in (m, r, *m.SOURCES))
        and tuple(plan["clock"]) == CLOCK
        and plan["stake"] == TON
        and plan["cap_bps"] == m.net.CAP
        and plan["cost"] == m.net.COST
        and plan["maturity"] == END
        and tuple(plan["targets"]) == TARGETS
        and plan["delay"] == 86400
        and plan["activation_buffer"] == 60
        and plan["sets"]
        == [
            {"n": n, "cutoff": cut, "effective": cut + DELAY}
            for cut, n in zip(CUTS, (14321, 14484), strict=True)
        ],
        "Unregistered first-15 release",
    )
    return plan


def validate(pair, parent, registered, evidence):
    require(set(pair) == {"market", "cash"}, "Missing market distribution or signed score")
    market, cash = pair["market"], pair["cash"]
    r.shape(market, parent.models["market"]["30"])
    r.shape(cash["signed"], parent.models["participants"]["30"]["signed"])
    meta, memory = market["meta"], cash["meta"]
    require(
        meta["age"] == AGE
        and meta["execution_allowed"] is memory["execution_allowed"] is False
        and meta["cutoff"] == memory["cutoff"] == registered["cutoff"]
        and meta["latest"] == memory["latest"] == evidence["latest"] <= registered["cutoff"]
        and meta["train_n"]
        == registered["n"]
        >= meta["n_active"]
        == memory["n_active"]
        == evidence["active"]
        and meta["n_active"] > meta["hits"] == evidence["hits"] > 0
        and meta["inputs"] == evidence["inputs"]
        and memory["cash"] == evidence["cash"]
        and tuple(v["seed"] for v in market["nets"]) == m.net.SEEDS
        and all(
            len(o["center"]) == len(o["scale"]) == m.net.D
            and min(o["scale"]) > 0
            and all(
                type(v) in (float, int) and math.isfinite(v) for v in (*o["center"], *o["scale"])
            )
            for o in (meta, memory)
        ),
        "Broken clocks, probability weights, or participant normalization",
    )


def load(expected, *, history=None, history_sha=None):
    spec = design()
    require(
        type(expected) is str and re.fullmatch(r"[a-f0-9]{64}", expected),
        "Use the trusted first-15 seal",
    )
    seal = read(BASE / "seal.json", expected)
    doc = read(BASE / "report.json", seal["report"])
    require(
        seal["code"] == digest(__file__)
        and seal["plan"] == doc["plan"] == PLAN
        and seal["execution_allowed"]
        is doc["execution_allowed"]
        is doc["delivery_verified"]
        is False
        and seal["entry"] == ENTRY
        and seal["weights"] == doc["weights"]
        and seal["sources"] == spec["sources"]
        and seal["membership"] == doc["membership"]
        and doc["added"] == spec["expected_mature"]
        and doc["archived"] == spec["expected_archive"]
        and type(seal["issued_ns"]) is int
        and spec["created_ns"] <= seal["issued_ns"] < (r.CUT + DELAY) * NS,
        "Unpublished or late first-15 weights",
    )
    entry = m.load(ENTRY, history=history, history_sha=history_sha)
    data = read(BASE / "weights.json", seal["weights"])
    require(
        data.keys() == doc["models"].keys() == set(map(str, CUTS)), "Unexpected training cutoff"
    )
    for record in spec["sets"]:
        name = str(record["cutoff"])
        require(set(data[name]) == set(TARGETS), "Missing exit model")
        for target in TARGETS:
            validate(data[name][target], entry, record, doc["models"][name][target])
    return Kit(expected, seal["issued_ns"], m.net.pn.frozen(data), entry)


def cutoff(t0, issued_ns):
    """The newest available cohort as of launch, with a full-day embargo."""
    require(type(t0) is int and type(issued_ns) is int and issued_ns > 0, "Invalid clock")
    if t0 * NS < issued_ns:
        return None
    return next((cut for cut in reversed(CUTS) if t0 >= cut + DELAY), None)


def observation(payload):
    """Project a closed input to its first 15 seconds. No future event details enter the features."""
    m.e.boundary(payload)
    launch, available = m.e._header(payload)
    require(available in m.e.AGES and available >= AGE, "Expected a closed prefix of at least 15s")
    prefix = m.e.truncate(payload, AGE) if available > AGE else payload
    launch, events, used = m.e._validated(prefix)
    require(used == AGE, "Incorrect prefix length")
    x, ref, offered = m.e.inputs(launch, events, AGE, "relative")
    adapter = m.features.strict.entry_model
    state = adapter.state({"launch": launch, "events": events})
    eligible, _, _, _, (cap,) = adapter.context(state, TON, ((105, 100),))
    require(
        eligible == offered and int(state["graduated_60s"]) == int(x["graduated_60s"]),
        "Prefix and offer are out of sync",
    )
    identity = m.people.people.interaction(
        launch, [dict(event, account=event["account"].upper()) for event in events]
    )
    require(
        identity["t0"] == launch["activation_utc"]
        and identity["jetton"].upper() == launch["account"].upper()
        and identity["issuer"] == m.people.people.tag(launch["request_sender"].upper()),
        "Inconsistent participant provenance",
    )
    if not offered:
        return prefix, identity, None, None
    if not ref:
        require(x["no_entry"] and not x["graduated_60s"], "Invalid dust quote")
        x = dict(x, no_entry=0)
    obs = m.features.check_observation(m.features.strict.before(x, state))
    minimum, visible, blocked = cap
    require(visible == obs["visible"] and blocked == obs["blocked"], "Different quote support")
    return prefix, identity, obs, minimum


def score(obs, experience, pair):
    empty = {
        "market_probabilities": None,
        "positive_cash_weight_share": None,
        "raw_mark_before_limits": None,
    }
    if obs is None:
        return empty
    if obs["blocked"]:
        return {
            "market_probabilities": {"up20_low": 0.0},
            "positive_cash_weight_share": 0.0,
            "raw_mark_before_limits": False,
        }
    probabilities, _ = m.estimate(obs, m.ZERO, pair["market"])
    if experience is None:
        return {**empty, "market_probabilities": probabilities}
    cash = pair["cash"]
    z = m.net.v.r.normalize(
        m.net.row(obs, experience), cash["meta"]["center"], cash["meta"]["scale"]
    )
    share = m.fitting.one_score(cash["signed"], z, 0)
    require(math.isfinite(share) and 0 <= share <= 1, "Invalid signed score")
    return {
        "market_probabilities": probabilities,
        "positive_cash_weight_share": share,
        "raw_mark_before_limits": share > 0.5,
    }


def forecast(payload, kit):
    prefix, identity, obs, minimum = observation(payload)
    t0 = identity["t0"]
    cut = cutoff(t0, kit.issued_ns)
    doc = {
        "version": kit.version,
        "execution_allowed": False,
        "delivery_verified": False,
        "conditional_payout": True,
        "jetton": identity["jetton"].upper(),
        "t0": t0,
        "creator": identity["issuer"],
        "age": AGE,
        "through_utc_exclusive": t0 + AGE,
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "prefix_schema": prefix["schema"],
        "clock_seconds": {"adaptive": list(CLOCK), "fixed80": [AGE, 20, 80]},
        "entry_utc": t0 + 20,
        "train_until": cut,
        "stake_nanoton": TON,
        "cap_bps": m.net.CAP,
        "pair_cost_nanoton": m.net.COST,
        "status": "before_publication",
        "visible_now": None,
        "min_out_raw": None,
        "history_status": "not_used",
        "history_sha256": None,
        "history_until": None,
        **{target: score(None, None, None) for target in TARGETS},
    }
    if cut is None:
        return doc
    doc["status"] = "unavailable"
    if obs is None:
        return doc
    doc.update(
        visible_now=obs["visible"],
        min_out_raw=minimum,
        status="blocked" if obs["blocked"] else "ok",
    )
    memory = None
    if not obs["blocked"]:
        snapshot = m.ledger_at(kit.entry, t0)
        if snapshot is None:
            doc["history_status"] = "no_valid_snapshot"
        else:
            memory = m.people._experience(identity, snapshot)[0]
            doc.update(
                history_status="ok", history_sha256=snapshot.pin, history_until=snapshot.until
            )
    for target in TARGETS:
        pair = kit.models[str(cut)][target]
        require(
            pair["market"]["meta"]["cutoff"] == pair["cash"]["meta"]["cutoff"] == cut,
            "Wrong weight calendar",
        )
        doc[target] = score(obs, memory, pair)
    return doc
