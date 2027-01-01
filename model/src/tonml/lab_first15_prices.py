"""Four 1-minute holding scenarios after observing the first 15 seconds. No order system."""

from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256

from . import lab_first15_model as m
from . import lab_first15_quotes as q
from . import lab_first15_shift as shift
from .core import END, HOME, TON, digest, encode, read, require

BASE = HOME / "lab_first15_prices"
PLAN = "0ec0df8dde1139e9e1fa2407d27274769fab197476713658258a74c06292585b"
ANCHOR = "97c3944a3d3a88ea214575c64e1f3d31940ebb6ada589404efc7bf2fea3cf566"
TRANSFER = "29539aedf84090bd2222200ccae2752afb65bd85c436d8efdeb7ec9df096b0ea"
api = shift.api
KEYS = api.KEYS
ONE = str(TON)
CLOCK = (15, 20, 80)
VALUES = {
    "p_confirmed_up20": "network",
    "p_confirmed_down20": "severe",
    "p_confirmed_positive": "positive",
    "p_possible_up20": "possible",
    "p_refusal": "refused",
    "p_unsupported": "unsupported",
}


@dataclass(frozen=True)
class Kit:
    version: str
    issued_ns: int
    models: object
    adjustments: object
    anchor: m.Kit


def design():
    p = read(BASE / "plan.json", PLAN)
    early = m.design()
    require(
        p["sets"] == early["sets"]
        and p["sources"]["anchor"] == ANCHOR
        and p["sources"]["transfer"] == TRANSFER
        and p["sources"]["base_history"] == m.r.PARENT
        and tuple(p["clock"]) == CLOCK
        and tuple(p["amounts"]) == api.AMOUNTS
        and p["maturity"] == END
        and p["delay"] + p["calendar_slack"] == m.DELAY
        and p["history"] == early["history"]
        and p["execution_allowed"] is p["delivery_verified"] is False
        and p["network_requests"] == 0
        and all(
            p["modules"][v.__name__] == digest(v.__file__)
            for v in (m, m.r, m.r.m, api, q, q.q, shift, shift.odds)
        ),
        "Changed stake protocol",
    )
    return p


def check_model(raw, reference, base, info, schedule):
    m.r.shape(raw, reference)
    common = raw["common"]
    comparison = base["fixed80"]["cash"]
    cash = raw["arms"][ONE]
    require(
        common["execution_allowed"] is False
        and common["n"] == schedule["n"] == info["n"]
        and common["latest"] == comparison["meta"]["latest"] == info["latest"] <= common["cutoff"]
        and common["cutoff"] == schedule["cutoff"] == comparison["meta"]["cutoff"]
        and common["hash"] == info["inputs"]
        and common["active"]
        == info["active"]
        == sum(v["market"]["n"] for v in raw["arms"].values())
        and tuple(x["seed"] for x in raw["nets"]) == api.net.SEEDS
        and cash["cash"]["hash"] == comparison["meta"]["cash"]
        and api.net.pn.frozen(cash["signed"]) == comparison["signed"]
        and all(tuple(cash["cash"][k]) == tuple(comparison["meta"][k]) for k in ("center", "scale"))
        and all(
            min(v["scale"]) > 0
            for v in (common, *(h[k] for h in raw["arms"].values() for k in ("market", "cash")))
        ),
        "Different chronology, signed model or training support",
    )


def load(expected, *, history=None, history_sha=None):
    q.q._pin(expected)
    p = design()
    seal = read(BASE / "seal.json", expected)
    doc = read(BASE / "report.json", seal["report"])
    anchor = m.load(ANCHOR, history=history, history_sha=history_sha)
    require(
        seal["code"] == digest(__file__)
        and seal["plan"] == doc["plan"] == PLAN
        and seal["weights"] == doc["weights"]
        and seal["sources"] == doc["sources"] == p["sources"]
        and seal["membership"] == doc["membership"]
        and doc["sets"] == p["sets"]
        and seal["execution_allowed"]
        is doc["execution_allowed"]
        is doc["delivery_verified"]
        is False
        and doc["archived"] == p["expected_archive"]
        and doc["added"] == p["expected_mature"]
        and type(seal["issued_ns"]) is int
        and anchor.issued_ns <= p["created_ns"] <= seal["issued_ns"] < m.r.AFTER * m.NS,
        "Unpublished or late first-15 price release",
    )
    prototype = m.r.m.load(m.r.PARENT).model
    raw = read(BASE / "weights.json", seal["weights"])
    require(set(raw) == set(map(str, m.CUTS)) == set(p["calibration"]), "Unexpected calendar")
    gains = {}
    for record in p["sets"]:
        name = str(record["cutoff"])
        check_model(raw[name], prototype, anchor.models[name], doc["models"][name], record)
        rule = p["calibration"][name]
        require(
            rule["cutoff"] == record["cutoff"]
            and rule["latest"] <= m.CUTS[0]
            and rule["profiles"] == 30_945,
            "Unregistered calibration calendar",
        )
        shift.adjustment(0.0, rule["coefficients"])
        gains[name] = rule["coefficients"]
    return Kit(
        expected, seal["issued_ns"], api.net.pn.frozen(raw), api.net.pn.frozen(gains), anchor
    )


def probabilities(row):
    if row is None:
        return dict.fromkeys(VALUES)
    result = {name: row[k] for name, k in VALUES.items()}
    require(
        all(v is None or math.isfinite(v) and 0 <= v <= 1 for v in result.values()),
        "Invalid probabilities",
    )
    up, down, win, upper, miss, unknown = result.values()
    if miss is None:
        require(up == down == win == 0 and upper is unknown is None, "Invalid physical zero")
    else:
        require(
            up <= win + 1e-12
            and up + unknown <= upper + 1e-12
            and upper + down + miss <= 1 + 1e-12
            and win + down + miss + unknown <= 1 + 1e-12,
            "Inconsistent money thresholds",
        )
    return result


def profile(z, cell, raw, shifted, *, published=True):
    card = {
        "stake_nanoton": int(z),
        "status": "unavailable" if published else "before_publication",
        "visible_now": None,
        "min_out_raw": None,
        "quoted_out_raw": None,
        "stationary_result_nanoton": None,
        "network": probabilities(raw),
        "transfer": probabilities(shifted),
        "positive_cash_weight_share": None,
        "raw_mark_before_limits": None,
    }
    if not published or cell is None:
        require(raw is shifted is None, "Forecast on an unsupported price")
        return card
    blocked = cell["blocked"]
    require(raw["signed"] == shifted["signed"], "Calibration changed signed selection")
    signed = 0.0 if blocked else raw["signed"]
    card.update(
        status="blocked" if blocked else "ok",
        visible_now=cell["visible"],
        min_out_raw=str(cell["min_out"]),
        quoted_out_raw=str(cell["quoted_out"]),
        stationary_result_nanoton=cell["net"],
        positive_cash_weight_share=signed,
        raw_mark_before_limits=None if signed is None else signed > 0.5,
    )
    return card


def forecast(payload, kit):
    prefix, identity, obs, limit = m.observation(payload)
    t0 = identity["t0"]
    cut = m.cutoff(t0, kit.issued_ns)
    doc = {
        "version": kit.version,
        "anchor_version": kit.anchor.version,
        "execution_allowed": False,
        "delivery_verified": False,
        "conditional_payout": True,
        "jetton": identity["jetton"].upper(),
        "creator": identity["issuer"],
        "t0": t0,
        "age": 15,
        "through_utc_exclusive": t0 + 15,
        "clock_seconds": list(CLOCK),
        "entry_utc": t0 + 20,
        "train_until": cut,
        "cap_bps": api.net.CAP,
        "pair_cost_nanoton": api.net.COST,
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "prefix_schema": prefix["schema"],
        "history_status": "not_used",
        "history_until": None,
        "history_sha256": None,
        "status": "ok" if cut is not None else "before_publication",
        "profiles": {},
    }
    if cut is None:
        doc["profiles"] = {z: profile(z, None, None, None, published=False) for z in KEYS}
        return doc
    version = str(cut)
    model = kit.models[version]
    cells = q.quotes(prefix)
    require(
        q.q.observation(cells[ONE]) == obs
        and (cells[ONE] is None or cells[ONE]["min_out"] == limit)
        and model["common"]["cutoff"] == cut,
        "Invalid input or clock",
    )
    anchor = m.forecast(prefix, kit.anchor)
    require(
        anchor["train_until"] == cut
        and anchor["prefix_sha256"] == doc["prefix_sha256"]
        and anchor["jetton"] == doc["jetton"],
        "Anchor reads a different prefix",
    )
    memory = None
    if any(v is not None and not v["blocked"] for v in cells.values()):
        snapshot = m.m.ledger_at(kit.anchor.entry, t0)
        if snapshot is None:
            doc["history_status"] = "no_valid_snapshot"
        else:
            memory = m.m.people._experience(identity, snapshot)[0]
            doc.update(
                history_status="ok", history_until=snapshot.until, history_sha256=snapshot.pin
            )
    probability = anchor["adaptive"]["market_probabilities"]
    adjusted = shift.predict(
        cells,
        model,
        memory,
        None if probability is None else probability["up20_low"],
        kit.adjustments[version],
    )
    for z in KEYS:
        raw = api.predict(cells[z], int(z), model, memory)
        doc["profiles"][z] = profile(z, cells[z], raw, adjusted[z])
    one = doc["profiles"][ONE]
    require(
        one["status"] == anchor["status"]
        and all(
            one[k] == anchor["fixed80"][k]
            for k in ("raw_mark_before_limits", "positive_cash_weight_share")
        )
        and (one["status"] != "ok" or doc["history_sha256"] == anchor["history_sha256"]),
        "1 TON invariant failed",
    )
    return doc
