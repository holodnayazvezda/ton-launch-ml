"""Uranus v3.1. Frozen CPU model. All inputs are local, no order or network API."""

from __future__ import annotations

import math
import re
import time
from hashlib import sha256
from itertools import pairwise
from types import SimpleNamespace

from model.engine.baseline import estimates as resilient
from model.engine.baseline.signals import shared
from model.engine.chain import verification as local
from model.engine.common.artifacts import DATA, encode, require

OUT = DATA / "baseline"
RUNTIME = OUT / "runtime"
KEYS = resilient.KEYS
EVENTS = (
    *local.risk.EVENTS[:-1],
    "gain_without_robust_confirmation",
    "gain_all_delay_pairs",
)
SCHEMA = "ton-final-uranus-20261230-v1"
NS = 10**9
SAFE = {
    **resilient.SAFE,
    "conditional_payout": True,
    "notional_only": True,
    "fill_verified": False,
    "trading_signal": False,
}
TERMS = {
    "clock_seconds": [15, 20, 80],
    "sell_decision_s": 75,
    "delay_seconds": list(range(5, 11)),
    "price_cap_bps": 500,
    "cost_nanoton": 6967256,
    "target_percent": 20,
}
Reject = local.Reject


def checked_model(m):
    """Materialize the verified export. The shared state occurs once on disk."""
    state, risk, heads = m["state"], m["risk"], m["heads"]
    require(
        m["schema"] == SCHEMA
        and m["venue"] == "uranus-v3.1"
        and m["choice"] == "levels"
        and m["delay_release"] == resilient.RELEASE
        and m["valid_from_ns"] == resilient.ISSUED_NS <= time.time_ns()
        and m["terms"] == TERMS
        and all(m[k] is v for k, v in SAFE.items())
        and state["id"] == resilient.PUBLISHED == risk["parent"]
        and risk["id"] == local.RISK
        and tuple(risk["events"]) == local.risk.EVENTS
        and "base" not in risk
        and "base" in state
        and state["base"]["base"]["id"] == m["prefix"]
        and state["until"] == state["base"]["until"] == resilient.CUT
        and state["base"]["base"]["until"] == resilient.PUBLISHED_CUT
        and heads["cut"] == resilient.CUT
        and heads["latest"] < heads["cut"]
        and heads["shared"]["launches"] == 157
        and heads["shared"]["profiles"] == 573
        and len(heads["without"]) == 55
        and tuple(m["events"]) == EVENTS
        and tuple(m["stakes"]) == KEYS,
        "Несовместимые веса, сроки или параметры модели",
    )
    return state, {**risk, "base": state}, heads


def adapter():
    """Optional dependencies for untrusted, raw TON Center response pages."""
    try:
        from model.engine.chain import decoder as engine
        from model.engine.chain import identity as first
    except ImportError:
        raise Reject(
            "Для исходных страниц установите пакеты из requirements.txt"
        ) from None
    return engine, first


def parse_pair(modules, factory, prefix, expected=None):
    """Validate before interpreting the order stream. Never accept a pre-scored file."""
    engine, first = modules
    if expected is not None:
        local._need(
            type(expected) in (tuple, list)
            and len(expected) == 2
            and all(
                type(h) is str and re.fullmatch("[0-9a-f]{64}", h) for h in expected
            ),
            "Нужны две контрольные суммы SHA-256",
        )
    try:
        pair, rows, src = engine._read_pair(factory, prefix, expected, first)
        q, records, flags = engine._decode(pair, rows, first)
        local._need(
            q["t0"] * NS >= resilient.ISSUED_NS,
            "Запуск был раньше публикации базовых весов",
        )
        require(
            q["ordered_transactions"] == [[r["lt"], r["hash"]] for r in records],
            "Order",
        )
        return {
            "prefix": q["prefix"],
            "records": records,
            "flags": list(flags),
            "files_sha256": src["files_sha256"],
            "matched_expected_sha256": expected is not None,
        }
    except Reject:
        raise
    except OSError:
        raise Reject("Не удалось прочитать локальные файлы") from None
    except Exception:  # noqa: BLE001 - user pages must not echo their content
        raise Reject(
            "Ошибка проверки цепочки, финальности или исполнения заявок"
        ) from None


def _profile(k, risk, delayed):
    state = risk["status"]
    level = delayed["p_confirmed_up20"]
    robust = delayed["p_resilient_up20"]
    require(
        state == delayed["status"]
        and risk["stake_nanoton"] == delayed["stake_nanoton"] == int(k),
        "Incompatible amounts",
    )
    probs = risk["conditional"]
    if state == "ok":
        require(
            len(probs) == 6
            and probs[5] == level
            and 0 < robust <= level < 1
            and robust == level * delayed["retention"],
            "Incompatible estimates",
        )
        values = [*probs[:5], level - robust, robust]
        require(
            all(math.isfinite(p) and 0 <= p <= 1 for p in values)
            and abs(math.fsum(values) - 1) < 1e-12,
            "Invalid distribution",
        )
        events = dict(zip(EVENTS, values, strict=True))
    else:
        expected = 0 if state == "blocked" else None
        require(
            state in ("blocked", "unavailable")
            and level == robust == expected
            and probs is None
            and delayed["retention"] is None,
            "Invalid closed profile",
        )
        events = None
    return {
        "stake_nanoton": int(k),
        "status": state,
        "p_up20": level,
        "p_up20_delay_5_10": robust,
        "quoted_out_raw": risk["quoted_out_raw"],
        "min_out_raw": risk["min_out_raw"],
        "events": events,
    }


def _delays(levels, px, records, heads):
    # The raw adapter has decoded each transaction exactly once. Preserve object
    # identity and reject a reader request for a different launch or record.
    table = {id(r): r for r in records}

    def transaction(row, t):
        require(row is table[id(row)] and t == levels["t0"], "Foreign transaction")
        return row

    idx = SimpleNamespace(transaction=transaction)
    reader = SimpleNamespace(probe=SimpleNamespace(feed=SimpleNamespace(idx=idx)))
    return resilient.prices(levels, px, records, reader, heads)[0]


def _heads(px, state, risk, chain, flags, records):
    """Reference algorithm. One shared chain and one shared vector of +20 probabilities."""
    base = local.prefix.forecast(px, state["base"]["base"])
    req = local.levels.pair.response(base, chain, flags, state["base"])
    limits = local.levels.first_limits(records, px["launch"]["request_sender"])
    levels = local.levels.response(req, *limits, state)
    raw = local._risk(levels, px, risk)
    require(raw["levels_sha256"] == resilient.hashed(levels), "Risk parent")
    return levels, raw["profiles"]


def _score(model, doc, *, heads_fn=shared):
    """Internal. Only parse_pair results and hash-pinned normalized examples are accepted upstream."""
    state, risk, delay = model
    px, records, flags = doc["prefix"], doc["records"], doc["flags"]
    launch = px["launch"]
    t0 = launch["activation_utc"]
    require(
        type(t0) is int
        and resilient.ISSUED_NS <= t0 * NS
        and (t0 + 15) * NS <= time.time_ns()
        and px["through_utc_exclusive"] == t0 + 15
        and 0 < len(records) < 1000
        and records[0]["utime"] == t0
        and records[0]["operation"] == "init"
        and all(
            0 <= r["age_seconds"] < 15
            and r["utime"] == t0 + r["age_seconds"]
            and r["account"] == launch["account"]
            for r in records
        )
        and all(
            a["lt"] < b["lt"] and a["utime"] <= b["utime"] for a, b in pairwise(records)
        ),
        "Out of scope or invalid prefix",
    )
    chain = resilient.hashed([[r["lt"], r["hash"]] for r in records])
    levels, profiles = heads_fn(px, state, risk, chain, flags, records)
    require(
        levels["chain_sha256"] == chain
        and levels["prefix_sha256"] == resilient.hashed(px)
        and levels["levels"] == resilient.PUBLISHED
        and levels["t0"] == t0
        and levels["token_sha256"]
        == sha256(launch["account"].upper().encode()).hexdigest()
        and set(profiles) == set(KEYS),
        "Parent identity",
    )
    delayed = _delays(levels, px, records, delay)
    return {
        "t0": t0,
        "token_sha256": levels["token_sha256"],
        "prefix_sha256": levels["prefix_sha256"],
        "chain_sha256": chain,
        "levels_sha256": resilient.hashed(levels),
        "files_sha256": doc["files_sha256"],
        "matched_expected_sha256": doc["matched_expected_sha256"],
        "transactions": len(records),
        "trades": len(px["events"]),
        "first_buyers": levels["first_buyers"],
        "profiles": {k: _profile(k, profiles[k], delayed[k]) for k in KEYS},
    }


def combine(readings, model_digest, *, source):
    """Reconcile separate views of one launch. Any disagreement suppresses the entire forecast."""
    local._need(1 <= len(readings) <= 3, "Нужно от одного до трёх чтений")
    first = readings[0]
    local._need(
        all(
            r["t0"] == first["t0"] and r["token_sha256"] == first["token_sha256"]
            for r in readings
        ),
        "Файлы относятся к разным запускам",
    )
    conflict = any(
        v[k] != first[k]
        for v in readings[1:]
        for k in ("prefix_sha256", "chain_sha256", "levels_sha256", "profiles")
    )
    fingerprints = [v["files_sha256"] for v in readings]
    distinct = len({encode(x) for x in fingerprints})
    result = {
        **SAFE,
        "schema": SCHEMA,
        "venue": "uranus-v3.1",
        "model_sha256": model_digest,
        "levels": resilient.PUBLISHED,
        "risk_release": local.RISK,
        "delay_release": resilient.RELEASE,
        "source": source,
        "t0": first["t0"],
        "token_sha256": first["token_sha256"],
        "observations": len(readings),
        "distinct_file_pairs": distinct,
        "files_sha256_list": fingerprints,
        "matched_expected_sha256": all(r["matched_expected_sha256"] for r in readings),
        "status": "conflict"
        if conflict
        else "observed"
        if len(readings) == 1
        else "consistent",
        "profiles": None,
        **{k: list(v) if isinstance(v, list) else v for k, v in TERMS.items()},
    }
    if not conflict:
        result.update(
            {
                k: first[k]
                for k in (
                    "profiles",
                    "chain_sha256",
                    "prefix_sha256",
                    "levels_sha256",
                    "transactions",
                    "trades",
                    "first_buyers",
                )
            }
        )
    return result
