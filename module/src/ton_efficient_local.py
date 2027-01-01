"""Strict, reusable offline scoring of one Factory page and one master prefix.

load() returns predict(factory_file, prefix_file, expected=None). Each call
reads and validates both files. No externally supplied decoded objects, order
placement, CLI, timestamp overrides or background updates.
"""

from __future__ import annotations

import time
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import ton_pattern_local as pattern
import ton_resilient_local as published
import ton_resilient_model as resilient
import ton_verified_local as local
import ton_watch as watch
from tonml.core import digest, read, require

SCHEMA = "ton-efficient-local-v1"
Reject = local.Reject
NS = 1_000_000_000
SAFE = {
    "execution_allowed": False,
    "delivery_verified": False,
    "shadow_only": True,
    "network_requests": 0,
    "promotion": False,
    "training": False,
    "harvest_allowed": False,
}

# Bound the two small ports (order counters and the public output envelope)
# to the exact implementations against which equivalence is tested.
_PINS = {
    watch: "f98d1830e675be3bb0e99639daf9cfb92f2eaa4d9bd75bbb4a9192c42872aece",
    watch.models: "915c2783d1f8d1e2e4c68d8ee056dd54cae120ae5223ec229973f0b11b9086af",
    published: "0ec5234215c15ceb0d454fa3715b49526626a9a09f974e2f4973b54463502a03",
    resilient: "d2caa4696d5f23ad95ef6d3c914ab3801fd7aec465054c9e625165729b49b10a",
    local.levels.pair: "184c774b9cc36d6677c37589f5eca94eb0b18cdce0f7003afdb5e6a54db718a3",
}


def _read_pair(factory_file, prefix_file, expected, first):
    feed = first.probe.feed
    blobs = [
        local._bytes(path, first.probe.MAX_BODY) for path in (factory_file, prefix_file)
    ]
    pins = tuple(sha256(blob).hexdigest() for blob in blobs)
    local._need(
        expected is None or tuple(expected) == pins,
        "Контрольные суммы файлов не совпали",
    )
    factory = local._page(blobs[0], feed.idx, feed.FACTORY)
    rows = local._page(blobs[1], feed.idx)
    pair = feed.factory_candidates(factory).get(rows[0]["account"])
    local._need(pair is not None, "Запуск отсутствует в Factory")
    local._window(pair[0]["factory_tx"]["chain_utc"], rows[0]["now"], pattern.ISSUED_NS)
    source = {
        "source": "local_files",
        "files_sha256": {"factory": pins[0], "prefix": pins[1]},
        "matched_expected_sha256": expected is not None,
        **dict.fromkeys(pattern.CHECKS, False),
    }
    return pair, rows, source


def _decode(pair, rows, first):
    """Combine closed_prefix, Request.counters and Levels' order validation.

    Both pages have passed _page, which orders the chain, verifies predecessor
    links, finality, account, uniqueness and every message envelope.
    """
    feed = first.probe.feed
    idx = feed.idx
    launch = feed.activation(pair, rows)
    t0 = rows[0]["now"]
    master = launch["account"]
    require(
        launch["activation_utc"] == t0
        and idx.successful(rows[0])
        and idx.number(rows[0]["prev_trans_lt"]) == 0,
        "Activation",
    )
    records, ids, events = [], [], []
    failed, accepted = set(), set()
    state = (0, 0, False)
    for i, tx in enumerate(rows):
        require(
            tx["account"] == master
            and t0 <= tx["now"] < t0 + 15
            and tx["emulated"] is False
            and tx["finality"] == "finalized",
            "Closed master prefix",
        )
        record = idx.transaction(tx, t0)
        op = idx.opcode(tx["in_msg"])
        require((op == idx.INIT_MEME) == (i == 0), "Activation operation")
        if op in (idx.INIT_MEME, idx.BUY_REQUEST, idx.SELL_REQUEST):
            local._need(record["terms"] == "decoded", "Неподтверждённые условия заявки")
        event = idx.trade(tx, record)
        if event is not None:
            state = idx.curve_step(launch["parameters"], state, record, event)
            events.append(event)
        if record["operation"] == "buy":
            actor = record["sender"]
            require(type(actor) is str, "Missing buyer")
            if event is not None:
                accepted.add(actor.upper())
            else:
                require(record["request_owner"] == actor, "Missing order owner")
                failed.add(actor.upper())
        records.append(record)
        ids.append(first._identity(tx))
    payload = first.make_prefix(launch, events, feed.FACTORY)
    payload.update(schema=first.probe.earliness.CLIPPED, through_utc_exclusive=t0 + 15)
    _, _, age = first.probe.earliness._validated(payload)
    require(age == first.AGE == 15, "Observation age")
    flags = (records[0]["query_id"] == 0, len(failed - accepted), len(failed))
    q = {"jetton": master, "t0": t0, "prefix": payload, "ordered_transactions": ids}
    return q, records, flags


def _record_reader(rows, records, t0):
    """Expose only the existing, validated transaction records to prices().

    Its dependency is passed per call. No module state is replaced or shared.
    Keying by object identity prevents a lookup by an untrusted hash alone.
    """
    table = {id(tx): (tx, r) for tx, r in zip(rows, records, strict=True)}

    def transaction(row, start):
        original, r = table[id(row)]
        require(original is row and start == t0, "Foreign transaction")
        return r

    idx = SimpleNamespace(transaction=transaction)
    return SimpleNamespace(probe=SimpleNamespace(feed=SimpleNamespace(idx=idx)))


def _sixth(levels, payload, rows, records, source, state, heads):
    # Same published API constants as ton_resilient_model._reader. All math,
    # owner exclusions, order linkage and profile checks remain in prices().
    reader = _record_reader(rows, records, levels["t0"])
    profiles, n = resilient.prices(levels, payload, rows, reader, heads)
    return {
        "schema": published.SCHEMA,
        "model": published.RELEASE,
        "mode": "published",
        "issued_ns": published.ISSUED_NS,
        "carrier_model": state["id"],
        "retention_model": published.RETENTION,
        "prefix_until": state["base"]["base"]["until"],
        "levels_until": state["until"],
        "retention_until": resilient.CUT,
        "levels_sha256": resilient.hashed(levels),
        "donor_launches": n,
        "profiles": profiles,
        "conditional_payout": True,
        "decision_s": 15,
        "sell_decision_s": 75,
        "price_cap_bps": 500,
        "target_percent": 20,
        "cost_nanoton": 6967256,
        "certificate_required": True,
        "delay_seconds": [5, 6, 7, 8, 9, 10],
        **{
            k: deepcopy(levels[k])
            for k in (
                "t0",
                "token_sha256",
                "chain_sha256",
                "prefix_sha256",
                "clock_seconds",
            )
        },
        **deepcopy(source),
        **resilient.SAFE,
    }


def _retire(result, t0, expiry, now):
    """At return time a previously eligible snapshot can only be removed."""
    reason = watch.models.snapshot_reason(t0, now, expiry)
    if reason is None:
        return result
    return {
        **result,
        "pressure": None,
        "status": "prefix_only",
        "reason": reason,
        "snapshot_current": now <= expiry,
    }


def load():
    """Check all published releases once, returning a strict local callable."""
    from tonml import lab_first15_probe as first

    require(
        all(digest(mod.__file__) == pin for mod, pin in _PINS.items()),
        "Changed efficient dependency",
    )
    # Invoke the public loader for its complete static release checks. It has
    # no API for obtaining its immutable preprocessed inputs, so reread those
    # by verified digest at startup, never per token.
    published.load(mode="published")
    doc = read(resilient.BASE / "release.json", published.RELEASE)
    require(
        doc["retention"] == published.RETENTION
        and doc["issued_ns"] == published.ISSUED_NS,
        "Resilient lineage",
    )
    heads = read(resilient.BASE / "retention.json", published.RETENTION)
    state, joint, risk = resilient.published_state()
    engine = watch.models.load(fast=True)
    require(
        engine.head == state["base"]["base"]
        and joint["issued_ns"] == pattern.ISSUED_NS < published.ISSUED_NS,
        "Different published Prefix",
    )
    expiry = engine.shadow.owners["expiry"]

    def predict(factory_file, prefix_file, expected=None):
        try:
            pair, rows, source = _read_pair(factory_file, prefix_file, expected, first)
            q, records, flags = _decode(pair, rows, first)
            primary = watch.forecast(q, engine)
            payload = q["prefix"]
            req = local.levels.pair.response(
                primary["prefix"],
                resilient.hashed(q["ordered_transactions"]),
                flags,
                state["base"],
            )
            counts = local.levels.first_limits(
                records, payload["launch"]["request_sender"]
            )
            levels = local.levels.response(req, *counts, state)
            sixth = None
            if q["t0"] * NS >= published.ISSUED_NS:
                sixth = _sixth(levels, payload, rows, records, source, state, heads)
            package = resilient.pattern_result(levels, payload, source, joint, risk)
            result = {
                "schema": SCHEMA,
                **deepcopy(source),
                **SAFE,
                "request": req,
                "pattern": package,
                "resilient": sixth,
                "resilient_status": "ok" if sixth is not None else "before_publication",
            }
            result["watch"] = _retire(primary, q["t0"], expiry, time.time_ns() // NS)
            return result
        except Reject:
            raise
        except OSError:
            raise Reject("Не удалось прочитать обычный локальный файл") from None
        except Exception:  # noqa: BLE001
            raise Reject(
                "Не пройдена проверка формата, цепочки, сообщений или расчёта"
            ) from None

    return predict
