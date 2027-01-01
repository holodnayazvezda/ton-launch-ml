"""Local first-purchase diagnostics for Uranus v3.1. No trading or network calls."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import math
import re
import sys
import time

import ton_sale_features as sf
from tonml.core import digest, encode, iso, read, require
from tonml.inference import decode
from tonml.serving import records

BASE = sf.BASE


def validate_head(h, head):
    size = sf.WIDTH[h]
    for k, width in (("market", size), ("full", size + 5)):
        require(
            len(head[k]) == width
            and all(type(a) in (float, int) and math.isfinite(a) for a in head[k]),
            "Invalid coefficients",
        )
    total = [0, 0, 0, 0]
    for owner, p in head["owners"].items():
        require(
            re.fullmatch("[a-f0-9]{64}", owner)
            and len(p) == 4
            and all(type(i) is int for i in p)
            and p[0] > 0
            and 0 <= p[1] <= p[2] <= p[3] <= p[0],
            "Invalid owner counts",
        )
        total = [a + b for a, b in zip(total, p, strict=True)]
    require(total == head["population"] and total[0] > 0, "Unbalanced census")


def load(pin=None):
    if pin is None:
        pin = (BASE / "release.sha256").read_text().strip()
    require(bool(re.fullmatch("[0-9a-f]{64}", pin)), "Expected a release SHA-256")
    seal = read(BASE / "release.json", pin)
    cfg = read(BASE / "plan.json", sf.PLAN)
    model = read(BASE / "weights.json", seal["artifacts"]["weights.json"])
    require(
        seal["schema"] == "ton-sale-export-v1"
        and model["plan"] == seal["plan"] == sf.PLAN
        and seal["sources"]["features"] == digest(sf.__file__)
        and seal["sources"]["inference"] == digest(__file__)
        and set(model["heads"]) == set(sf.HEADS)
        and type(seal["published_ns"]) is int
        and model["cut"]
        == cfg["cut"]
        <= seal["published_ns"] // 10**9
        <= time.time_ns() // 10**9
        and model["expiry"] == cfg["cut"] + cfg["maximum_snapshot_age_seconds"]
        and model["execution_allowed"] is False,
        "Incompatible model or clock",
    )
    for h in sf.HEADS:
        validate_head(h, model["heads"][h])
    return {**model, "published_ns": seal["published_ns"], "release": pin}


def forecast(payload, model):
    prefix, launch, events = sf.closed(payload)
    t0 = launch["activation_utc"]
    require(
        t0 * 10**9 >= model["published_ns"],
        "Launch predates publication. Use a later launch",
    )
    usable = t0 <= model["expiry"]
    items = sf.features(launch, events)
    output = []
    for item in items:
        early = sf.predict(
            model["heads"]["early"], item.early, item.owner, usable=usable
        )
        remaining = (
            sf.predict(
                model["heads"]["remaining"], item.remaining, item.owner, usable=usable
            )
            if item.remaining is not None
            else None
        )
        output.append(
            {
                "owner_sha256": item.owner,
                "first_purchase_age_s": item.age,
                "first_purchase_nanoton": item.paid,
                "at_first_buy_replay": early,
                "sold_before_15": item.remaining is None,
                "remaining_at_15": remaining,
            }
        )
    return {
        "schema": "ton-sale-response-v1",
        "token_sha256": sf.tag(launch["account"]),
        "activation_utc": t0,
        "prefix_sha256": hashlib.sha256(encode(prefix)).hexdigest(),
        "prefix_s": 15,
        "release": model["release"],
        "owner_snapshot": "as_of_activation" if usable else "expired",
        "cut": model["cut"],
        "endpoint_exclusive_utc": t0 + 30,
        "buyers": output,
        "execution_allowed": False,
        "delivery_verified": False,
        "retrospective_first_buy": True,
    }


def status(model):
    return {
        "release": model["release"],
        "published_utc": iso(model["published_ns"] // 10**9),
        "valid_owner_snapshot_through": iso(model["expiry"]),
        "owner_snapshot_current": time.time_ns() // 10**9 <= model["expiry"],
        "training_pairs": {k: r["population"][0] for k, r in model["heads"].items()},
        "execution_allowed": False,
        "network_requests": 0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument(
        "--input",
        help="JSONL file with closed TON +15 or minute prefixes, '-' for stdin",
    )
    ap.add_argument("--sha256", help="Override release pin with a trusted SHA-256")
    opts = ap.parse_args()
    row = 0
    try:
        model = load(opts.sha256)
        if opts.check:
            sys.stdout.buffer.write(encode(status(model), pretty=True))
            return 0
        with (
            contextlib.nullcontext(sys.stdin.buffer)
            if opts.input == "-"
            else open(opts.input, "rb")
        ) as src:
            for row, raw in enumerate(records(src, True), 1):
                result = forecast(decode(raw), model)
                sys.stdout.buffer.write(encode(result))
                sys.stdout.buffer.flush()
        require(row > 0, "Empty input")
        return 0
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        msg = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(f"Input {row}. {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
