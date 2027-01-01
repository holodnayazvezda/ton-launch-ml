"""Offline chain from the registered periods to the frozen prediction rows.

The timestamp checks are consistency checks on local logs, not notarization.
"""

from __future__ import annotations

import json
from hashlib import sha256

from tonml.core import DATA, encode, iso, read, require

from . import market as m
from . import release

PLAN = "819647d735b3d492f30d3f3fca865b906dd814c408d4e100cb86d6100b846a31"
PINS = {
    "later": {
        "window": "20261230T140000Z_20261230T230000Z",
        "lock": "3c805a919f7acddfac055e676d9cff5605ea4ee4aa48974bc73275a3f6823f0d",
        "boundary": "e9dd9c397e8f06a453ca7287cbb5f2483d0283c47c1ef1978416d6348680628b",
        "first": "c616df042c92a27ce34237f57b382401a5974a6ee10959218fba5d571e5f996f",
        "late": "3ea9ce9c370d09c9813e5ae7592eed6847d9078c7f45f1fbc4065a9dc26f1417",
    },
    "after_freeze": {
        "window": "20261230T234500Z_20261231T001500Z",
        "lock": "42ec916ae71adc63f266bf23ce1bec68e0b0f89fb24a05f99f739101896c9238",
        "boundary": "f75f4d506f286c989bc1efdf19a52b470103bf8f56cf1b1a1a0e1f72bf5c126f",
        "first": "366b82b9ce74b63f4960a5da0f9b5f736d8415d06f74bb4932bbb54b24c50558",
        "late": "415e5748718f2a203299b9e4f5f6181259b92e422412784f6e19a74bc836986a",
    },
}
INCLUDED = (
    "commitment.json",
    "manifest.json",
    "first/requests.jsonl",
    "late/requests.jsonl",
)
NS = 10**9


def lines(path, pin):
    require(path.resolve() == path and path.is_file(), "Indirect evidence path")
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == pin, "Modified records")
    return list(map(json.loads, payload.splitlines()))


def timing(requests, before, after, receipt):
    require(requests and before <= after, "Missing time boundary")
    prev = before
    for i, record in enumerate(requests, 1):
        require(
            record["commitment_sha256"] == receipt
            and prev <= record["start_ns"] <= record["finished_ns"] <= after
            and record["seq"] == i
            and record["http"] == 200
            and record["status"] == "stored",
            "Inconsistent acquisition log",
        )
        prev = record["finished_ns"]
    return {
        "requests": len(requests),
        "start_ns": requests[0]["start_ns"],
        "end_ns": prev,
    }


def receipt(tag, card, issued_ns):
    ids = PINS[tag]
    top = release.BASE / "audit"
    protocol = read(top / "protocol.json", PLAN)
    local = top / tag
    origin = DATA / "ton_ml_windows" / ids["window"]
    lock = read(local / "lock.json", ids["lock"])
    close = read(local / "boundary.json", ids["boundary"])
    seal = read(origin / "commitment.json", lock["pin"])
    manifest = read(origin / "manifest.json", close["pins"]["manifest"])
    summary = read(local / "scores.json", card["audit_pins"][tag])
    sample = card["samples"][tag]
    n = sample["cases"]
    require(
        0
        < n
        == lock["count"]
        == seal["count"]
        == summary["launches"]
        == manifest["launches"]
        == manifest["first_minute_verified"]
        == sample["cases"]
        and lock["inputs"] == seal["inputs_sha256"]
        and seal["plan_sha256"] == close["pins"]["plan"]
        and close["pins"]["commitment"] == lock["pin"] == manifest["commitment_sha256"]
        and lock["window"]
        == ids["window"]
        == close["window"]
        == seal["window"]
        == manifest["window"]
        and summary == card["audit"][tag]
        and summary["bundle"] == lock["model"] == release.BUNDLE == protocol["bundle"]
        and summary["evaluation"] == lock["plan"] == PLAN
        and not protocol["refit"]
        and [iso(close["start"]), iso(close["end"])] == protocol["evaluation"][tag]
        and manifest["ready"]
        and close["complete"]
        and not close["execution_allowed"]
        and not manifest["unknown_inputs"]
        and not manifest["unknown_outcomes"]
        and not lock["execution_allowed"]
        and seal["additional_sha256"] == lock["out"],
        "Unpaired archive evidence",
    )
    sealed = seal["sealed_utc_ns"]
    first = timing(
        lines(origin / "first/requests.jsonl", ids["first"]),
        max(issued_ns, (close["end"] + 120) * NS),
        sealed,
        None,
    )
    late = timing(
        lines(origin / "late/requests.jsonl", ids["late"]),
        max(sealed, (close["end"] + m.READY) * NS),
        close["ended_ns"],
        lock["pin"],
    )
    forecasts = lines(local / "additional.jsonl", lock["out"])
    require(
        len(forecasts) == len({r["token"] for r in forecasts}) == n,
        "Invalid observation coverage",
    )
    targets = lines(
        release.BASE / "runtime/samples" / tag / "reference.jsonl", sample["scores"]
    )
    # Rebuild the exact evaluated file. No outcome can be missing or silently substituted.
    digest = sha256()
    for r, y in zip(forecasts, targets, strict=True):
        require(
            r["model"] == release.BUNDLE
            and not r["execution_allowed"]
            and r["scores"] == y["predictions"]
            and r["token"] == y["token"] == m.token(r["jetton"])
            and r["prefix"] == y["prefix"]
            and close["start"] <= r["t0"] < close["end"] + 60
            and r["post_lock"]
            == (tag == "after_freeze")
            == (r["t0"] * NS >= issued_ns),
            "Different input, time, or prediction",
        )
        values = {k: v for k, v in r.items() if k not in ("jetton", "prefix_sha256")}
        digest.update(encode({**values, "outcomes": y["outcomes"]}))
    require(digest.hexdigest() == summary["file"], "Different scored rows")
    return {
        "input_transfer": first,
        "forecasts_ns": sealed,
        "outcome_transfer": late,
        "n": n,
        "receipt": ids["lock"],
        "predictions": lock["out"],
        "evaluated": summary["file"],
        "external_timestamp": False,
        "live_execution": False,
    }
