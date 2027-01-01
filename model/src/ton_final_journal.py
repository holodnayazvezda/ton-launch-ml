"""Replay closed REST TON Watch sessions from disk. Do not contact the indexer."""

from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path

import ton_final_core as core
from ton_final_batch import _object, _resolve
from tonml.core import require

SCHEMA = "ton-watch-v1"
LIMIT = 64 * 1024**2
_KEY = r"0:[A-Fa-f0-9]{64}"


def _raw(parent, name, expected=None, limit=262144):
    data = core.local._bytes(_resolve(parent, name), limit)
    pin = sha256(data).hexdigest()
    require(expected is None or expected == pin, "Journal checksum")
    return data, pin


def _decode(value):
    return json.loads(value.decode("utf-8"), object_pairs_hook=_object)


def inspect(folder, expected):
    root = Path(folder).resolve(strict=True)
    raw, pin = _raw(root, "seal.json", expected)
    seal = _decode(raw)
    head = _decode(_raw(root, "open.json", seal["header"])[0])
    require(
        head["schema"] == seal["schema"] == SCHEMA
        and head["wire"] is None
        and head["execution_allowed"] is False
        and seal["execution_allowed"] is False
        and head["shadow_only"] is True
        and seal["shadow_only"] is True
        and seal["reason"]
        in ("finished", "budget", "interrupt", "drift", "http_refusal"),
        "Expected closed REST observations only",
    )
    body, _ = _raw(root, "events.jsonl", seal["events"], LIMIT)
    records = body.splitlines()
    require(len(records) == seal["lines"] == seal["requests"], "Missing journal rows")
    launches = {}
    for n, line in enumerate(records, 1):
        row = _decode(line)
        require(
            row["event"] == "http" and n == row["request"] == row["seq"], "Journal gap"
        )
        job = row["job"]
        kind = job["kind"]
        parsed = row["parsed"]
        require(kind in ("factory", "activation", "score"), "Unknown request")
        if kind == "factory":
            for addr in parsed.get("discovered", ()):
                require(
                    re.fullmatch(_KEY, addr) and row["meta"]["status"] == 200,
                    "Factory discovery",
                )
                launches.setdefault(
                    addr, {"sequence": n, "digest": row["sha256"], "scores": []}
                )
        elif kind == "score":
            addr = job["account"]
            require(
                addr in launches and n > launches[addr]["sequence"],
                "No earlier factory",
            )
            series = launches[addr]["scores"]
            require(
                job["offset"] in (15, 17, 19)
                and (not series or job["offset"] > series[-1]["job"]["offset"]),
                "Wrong offset or duplicate read",
            )
            series.append(row)
    require(len(launches) == seal["progress"]["factory"], "Launch count")
    return root, pin, seal, launches


def replay(folder, predict, expected=None):
    """Recompute the complete session before emitting any output. Never replay as live."""
    try:
        root, pin, seal, launches = inspect(folder, expected)
        answers = []
        for address, record in launches.items():
            token = sha256(address.upper().encode()).hexdigest()
            scores = record["scores"]
            result = {
                **core.SAFE,
                "source": "closed_session",
                "archive_only": True,
                "session_sha256": pin,
                "session_pinned": expected is not None,
                "stop_reason": seal["reason"],
                "token_sha256": token,
                "observations": len(scores),
                "profiles": None,
            }
            if len(scores) != 3 or not all(
                v["meta"]["status"] == 200
                and v.get("delivery", {}).get("timely") is True
                and v["meta"]["query_to_exclusive"] - v["meta"]["query_from"] == 15
                for v in scores
            ):
                answers.append({**result, "status": "incomplete"})
                continue
            factory = _resolve(root, f"http/{record['sequence']:06}.bin")
            inputs = [
                (
                    factory,
                    _resolve(root, f"http/{v['request']:06}.bin"),
                    (record["digest"], v["sha256"]),
                )
                for v in scores
            ]
            evaluated = predict(inputs)
            require(
                evaluated["token_sha256"] == token
                and evaluated["matched_expected_sha256"] is True
                and all(v["meta"]["query_from"] == evaluated["t0"] for v in scores),
                "Misaligned activation",
            )
            changed = any(v["parsed"].get("changed") for v in scores)
            if evaluated["status"] == "conflict" or changed:
                answers.append({**result, "t0": evaluated["t0"], "status": "conflict"})
                continue
            require(
                all(
                    all(
                        v["parsed"][k] == evaluated[k]
                        for k in ("prefix_sha256", "chain_sha256")
                    )
                    for v in scores
                ),
                "Page identity",
            )
            answers.append({**evaluated, **result, "profiles": evaluated["profiles"]})
        require(answers, "No launches")
        _raw(root, "seal.json", pin)
        return answers
    except core.Reject:
        raise
    except Exception:  # noqa: BLE001 - never expose untrusted fields
        raise core.Reject(
            "Не удалось проверить завершённую REST-сессию TON Watch"
        ) from None
