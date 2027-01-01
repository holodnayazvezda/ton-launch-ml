"""Public prefix contract. This module and the scoring code require only Python 3.11+."""

from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path

from .core import (
    FRESH_START,
    OBSERVE,
    digest,
    encode,
    iso,
    read,
    require,
    utc,
)
from .features import native_prefix
from .protocol import PLAN, classify, models
from .score import ADDRESS

PIN = "84d6a9fc149eef6ca241afd666fe1bef060b745db67245b6cc10d1e7269c61bf"
SCHEMA = "ton-uranus-v3.1-minute-v1"
ROOT_FIELDS = ("schema", "network", "quote", "factory", "through_utc_exclusive", "launch", "events")
LAUNCH = ("account", "activation_utc", "request_sender", "initial_buy_nanoton", "parameters")
PARAMS = ("alpha", "beta", "base_fee_bps", "on_sell_supply", "raising_funds")
EVENT = (
    "account",
    "transaction_hash",
    "transaction_lt",
    "event_utc",
    "trader",
    "side",
    "origin",
    "quote_nanoton",
    "jetton_raw",
    "circulating_supply_raw",
    "raised_funds_nanoton",
    "graduated",
)


def unique_fields(items):
    mapping = dict(items)
    require(len(mapping) == len(items), "Duplicate JSON field")
    return mapping


def decode(raw):
    def invalid(_):
        raise ValueError("Non-finite number")

    return json.loads(raw, object_pairs_hook=unique_fields, parse_constant=invalid)


def _exact(row, fields):
    require(isinstance(row, dict) and set(row) == set(fields), f"Expected exactly {', '.join(fields)}")


def _amount(value, low=0, limit=1 << 128):
    require(type(value) is int and low <= value < limit, "Expected raw integer in range")
    return value


def _address(value):
    require(isinstance(value, str) and ADDRESS.fullmatch(value), "Use a raw workchain-0 TON address")
    return value.upper()


def _validate_contract(l):
    _exact(l, LAUNCH)
    p = l["parameters"]
    _exact(p, PARAMS)
    _amount(l["initial_buy_nanoton"])
    _amount(l["activation_utc"], 1, 253402300800 - OBSERVE)
    for k in PARAMS:
        if k == "base_fee_bps":
            _amount(p[k], 0, 10_000)
        else:
            _amount(p[k], 1)
    require(p["alpha"] > p["on_sell_supply"], "Bad supply ceiling")
    return dict(l, account=_address(l["account"]), request_sender=_address(l["request_sender"]))


def _verified_events(l, events):
    """Check ordering, integer curve transitions and origin. Network completeness is a caller assertion."""
    require(isinstance(events, list), "events must be a list")
    p = l["parameters"]
    t0 = l["activation_utc"]
    prev_t = t0
    prev_lt = 0
    supply = raised = 0
    grad = False
    seen = set()
    rows = []
    for i, e in enumerate(events):
        _exact(e, EVENT)
        require(not grad, "Trade after graduation")
        require(_address(e["account"]) == l["account"], "Wrong jetton account")
        tid = e["transaction_hash"]
        require(
            isinstance(tid, str) and re.fullmatch("[0-9a-fA-F]{64}", tid) and tid.lower() not in seen,
            "Invalid or duplicate transaction",
        )
        seen.add(tid.lower())
        ts = _amount(e["event_utc"], prev_t, t0 + OBSERVE)
        prev_t = ts
        prev_lt = _amount(e["transaction_lt"], prev_lt + 1, 1 << 64)
        owner = _address(e["trader"])
        buy = e["side"] == "buy"
        require(buy or e["side"] == "sell", "Unknown swap direction")
        require(type(e["graduated"]) is bool, "Invalid graduation flag")
        grad = e["graduated"]
        q, u = _amount(e["quote_nanoton"], 1), _amount(e["jetton_raw"], 1)
        s = _amount(e["circulating_supply_raw"])
        r = _amount(e["raised_funds_nanoton"])
        if i == 0 and l["initial_buy_nanoton"]:
            require(
                buy
                and ts == t0
                and e["origin"] == "factory_initial_buy"
                and l["request_sender"] == owner,
                "Initial buy missing or inconsistent",
            )
            if not grad:
                require(
                    q == l["initial_buy_nanoton"] * 10_000 // (10_000 + p["base_fee_bps"]),
                    "Inconsistent initial amount",
                )
        else:
            require(e["origin"] == "ordinary_trade", "Unexpected trade origin")
        reserve = p["beta"] + raised
        remaining = p["alpha"] - supply
        if buy:
            require(s == supply + u and r == raised + q, "Inconsistent buy state")
            require(grad or u == remaining * q // (reserve + q), "Inconsistent curve price")
        else:
            gross = reserve * u // (remaining + u)
            require(
                not grad
                and s == supply - u
                and r == raised - gross
                and any(q == gross * 10_000 // (10_000 + p["base_fee_bps"] + k) for k in (0, 50, 60)),
                "Inconsistent sell or unsupported partner fee",
            )
        require(
            ((s == p["on_sell_supply"] or r == p["raising_funds"]) if grad else s < p["on_sell_supply"]),
            "Inconsistent graduation state",
        )
        supply, raised = s, r
        rows.append(dict(e, trader=owner, age_seconds=ts - t0))
    require(rows or not l["initial_buy_nanoton"], "Missing activation purchase")
    return rows


def make_prefix(launch, events, factory):
    """Project a verified archive to the public wire format. No outcomes or late event counts."""
    t0 = launch["activation_utc"]
    return dict(
        schema=SCHEMA,
        network="ton-mainnet",
        quote="TON",
        factory=factory,
        through_utc_exclusive=t0 + OBSERVE,
        launch={k: launch[k] for k in LAUNCH},
        events=[
            {
                k: (False if k == "graduated" and e[k] is None and e["side"] == "sell" else e[k])
                for k in EVENT
            }
            for e in events
            if t0 <= e["event_utc"] < t0 + OBSERVE
        ],
    )


def inputs(payload, bundle):
    _exact(payload, ROOT_FIELDS)
    require(
        payload["schema"] == SCHEMA
        and payload["network"] == "ton-mainnet"
        and payload["quote"] == "TON"
        and _address(payload["factory"]) == bundle["factory"],
        "Expected the declared TON mainnet Uranus v3.1 factory",
    )
    launch = _validate_contract(payload["launch"])
    require(
        _amount(payload["through_utc_exclusive"]) == launch["activation_utc"] + OBSERVE,
        "The complete first minute must be supplied, through t0+60 exclusive",
    )
    events = _verified_events(launch, payload["events"])
    return native_prefix(launch, events)


def release(folder=None):
    require(digest(PLAN) == PIN, "Changed reference protocol")
    protocol, bundles = models()
    if folder is None:
        main = protocol["main"]
        return bundles[main], protocol["files"][main]["sha256"]
    root = Path(folder)
    status = read(root / "complete.json")
    variant = status["native_primary"]
    require(variant in bundles, "Unrecognized model variant")
    path = root / ("native_" + variant + ".json")
    model = read(path, status["files"][path.name])
    require(
        model["variant"] == variant
        and model["factory"] == bundles[variant]["factory"]
        and model["clock"] == "activation"
        and model["valid_from"] == FRESH_START,
        "Incompatible refitted model",
    )
    return model, digest(path)


def forecast(payload, bundle, model_sha):
    x = inputs(payload, bundle)
    require(x["t0"] >= utc(bundle["valid_from"]), "Activation predates the end of training")
    output = classify(bundle, x)
    stopped = bool(x["graduated_60s"])
    result = dict(
        jetton=x["jetton"],
        decision_utc=iso(x["t0"] + OBSERVE),
        model=bundle["algorithm"] + "_" + bundle["variant"],
        model_sha256=model_sha,
        prefix_sha256=sha256(encode(payload)).hexdigest(),
        trades=x["trades"],
        buyers=x["buyers"],
        curve_cap_ton=None if stopped else x["curve_cap_ton"],
        buy_ton=x["buy_ton"],
        status="graduated" if stopped else ("watch" if output["watch"] else "skip"),
        probabilities=None if stopped else {k: v for k, v in output.items() if k.startswith("p_")},
        mode="research_only",
    )
    return result
