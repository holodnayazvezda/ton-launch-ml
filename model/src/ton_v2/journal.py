"""Command-line timing, append-as-you-go records and bounded offline inspection.

Hash chaining detects broken order and accidental edits when checked against
the closing receipt. It does not authenticate the author of a file.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

from tonml.core import encode, require

from . import kernel as k
from . import release

MAX_BYTES = 262144
FIRST = "0" * 64
LOG_SCHEMA = "ton-v2-local-run-1"


def summary_ms(times):
    n = len(times)
    if not n:
        return {"n": 0}
    xs = sorted(x / 1e6 for x in times)
    return {
        "n": n,
        "p50_ms": xs[(n - 1) // 2],
        "p95_ms": xs[math.ceil(0.95 * n) - 1],
        "p99_ms": xs[math.ceil(0.99 * n) - 1],
        "max_ms": xs[-1],
        "over_budget": sum(v > k.BUDGET_MS for v in xs),
    }


def timed(predict, readings):
    """Wall clock includes raw file I/O and validation, excludes waiting for the caller."""
    begin = time.perf_counter_ns()
    row = predict(readings)
    return attach(row, time.perf_counter_ns() - begin)


def attach(row, duration):
    require(
        type(duration) is int
        and duration >= 0
        and row["execution_allowed"] is False
        and row["v2"]["sha256"] == release.BUNDLE,
        "Unexpected inference reply",
    )
    late = duration > k.BUDGET_MS * 1_000_000
    v2 = row["v2"]
    if late and v2["policy"]["state"] == "watch":
        # Preserve diagnostics, suppress the stale nomination.
        v2 = {
            **v2,
            "policy": {
                "state": "abstain",
                "reason": "local_timeout",
                "stake_nanoton": None,
            },
        }
    return {**row, "v2": v2, "local_inference_ns": duration, "over_budget": late}


def message(row):
    """Record a per-input timestamp, including when validation failed."""
    return {**row, "run_model_sha256": release.BUNDLE, "recorded_ns": time.time_ns()}


class Journal:
    """Create exclusively. A clean footer is required to call the journal complete."""

    def __init__(self, path):
        self.path = Path(path)
        self.stream = None
        self.prev = FIRST
        self.n = 0
        self.footer = None

    def __enter__(self):
        self.path = self.path.parent.resolve(strict=True) / self.path.name
        self.stream = open(
            self.path, "xb", opener=lambda file, flags: os.open(file, flags, 0o600)
        )
        return self

    def _emit(self, payload):
        packet = {
            "schema": LOG_SCHEMA,
            "index": self.n,
            "previous": self.prev,
            "data": payload,
        }
        self.prev = sha256(encode(packet)).hexdigest()
        wire = encode({**packet, "sha256": self.prev})
        require(len(wire) <= MAX_BYTES, "Oversized result")
        self.stream.write(wire)
        self.stream.flush()
        return self.prev

    def add(self, row):
        require(
            self.footer is None and row["execution_allowed"] is False,
            "Unexpected state",
        )
        self.n += 1
        self._emit(row)

    def __exit__(self, kind, value, traceback):
        try:
            if kind is None:
                self.n += 1
                self.footer = self._emit(
                    {"closed": True, "records": self.n - 1, "model": release.BUNDLE}
                )
                os.fsync(self.stream.fileno())
        finally:
            self.stream.close()


def read_journal(path, expected=None):
    prev = FIRST
    end = False
    n = 0
    with Path(path).open("rb") as f:
        while line := f.readline(MAX_BYTES + 1):
            require(
                not end and len(line) <= MAX_BYTES and line.endswith(b"\n"),
                "Incomplete or oversized journal entry",
            )
            record = json.loads(line.decode("utf-8"))
            require(
                type(record) is dict and encode(record) == line,
                "Noncanonical journal entry",
            )
            stamp = record.pop("sha256")
            require(
                record["schema"] == LOG_SCHEMA
                and stamp == sha256(encode(record)).hexdigest()
                and record["previous"] == prev
                and record["index"] == n + 1,
                "Broken journal sequence",
            )
            prev = stamp
            row = record["data"]
            if "closed" in row:
                require(
                    row == {"closed": True, "records": n, "model": release.BUNDLE},
                    "Bad footer",
                )
                end = True
                continue
            require(
                row["run_model_sha256"] == release.BUNDLE
                and row["execution_allowed"] is False
                and type(row["recorded_ns"]) is int,
                "Invalid journal content",
            )
            n += 1
            yield row
    require(
        end and (expected is None or expected == prev),
        "Journal is incomplete or does not match the receipt",
    )


def _remember(results, token, identity, state, estimate):
    if token not in results:
        results[token] = (identity, state, estimate)
    elif (
        results[token][0] != identity
        or results[token][1] == "conflict"
        or state == "conflict"
    ):
        results[token] = (None, "conflict", None)
    elif state == "abstain":
        results[token] = (identity, state, None)


def coverage(records, tokens):
    """Count one first consistent output per launch. Wall clock is local and unauthenticated."""
    usable = [info for token, info in records.items() if tokens[token][1] != "conflict"]
    ages = [v[0] for v in usable]
    start, entry, _ = release.core.TERMS["clock_seconds"]
    ns = 10**9
    return {
        "consistent_unique": len(usable),
        "zero_trades": sum(trades == 0 for _, trades in usable),
        "first_record_before_cutoff": sum(age < start * ns for age in ages),
        "first_record_in_interval": sum(start * ns <= age < entry * ns for age in ages),
        "first_record_after_or_at_entry": sum(age >= entry * ns for age in ages),
        "interval_seconds": [start, entry],
        "timeliness_verified": False,
    }


def inspect(path, expected=None):
    return inspect_rows(
        read_journal(path, expected), receipt_checked=expected is not None
    )


def inspect_rows(rows, *, receipt_checked):
    status = Counter()
    times = []
    tokens = {}
    post_lock = set()
    initial = {}
    for row in rows:
        state = row["status"]
        require(
            state in ("invalid", "consistent", "observed", "conflict"), "Unknown output"
        )
        status[state] += 1
        if state == "invalid":
            continue
        token = row["token_sha256"]
        v2 = row["v2"]
        require(
            v2["sha256"] == release.BUNDLE and not v2["execution_allowed"],
            "Wrong journal version",
        )
        if "local_inference_ns" in row:
            times.append(row["local_inference_ns"])
        if v2["weights_precede_launch"]:
            post_lock.add(token)
        if state == "conflict":
            _remember(tokens, token, None, "conflict", None)
        else:
            signature = (
                row["prefix_sha256"],
                row["levels_sha256"],
                row["chain_sha256"],
                row["t0"],
                row["trades"],
            )
            require(
                type(row["t0"]) is int
                and type(row["trades"]) is int
                and row["trades"] >= 0,
                "Invalid input time or activity",
            )
            age = row["recorded_ns"] - row["t0"] * 10**9
            initial.setdefault(token, (age, row["trades"]))
            decision = v2["policy"]["state"]
            _remember(tokens, token, signature, decision, v2["by_nanoton"])
    per = {}
    for key in k.m.KEYS:
        amounts = [
            values[key]
            for _, _, values in tokens.values()
            if values and values.get(key)
        ]
        if amounts:
            per[key] = {
                "n": len(amounts),
                "mean_capped_roi": math.fsum(p["expected_capped_roi"] for p in amounts)
                / len(amounts),
                "mean_risk": math.fsum(p["p_stressed_loss20"] for p in amounts)
                / len(amounts),
            }
    return {
        "version": release.BUNDLE,
        "execution_allowed": False,
        "records": sum(status.values()),
        "status": dict(status),
        "unique_launches": len(tokens),
        "duplicates": sum(status.values()) - status["invalid"] - len(tokens),
        "post_lock": len(post_lock),
        "input_coverage": coverage(initial, tokens),
        "unique_outcomes": dict(Counter(tag for _, tag, _ in tokens.values())),
        "amounts": per,
        "local_latency": summary_ms(times),
        "receipt_checked": receipt_checked,
    }
