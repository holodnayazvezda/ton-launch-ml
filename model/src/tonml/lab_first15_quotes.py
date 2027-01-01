"""Four exact entry quotes computed strictly before second 15. No outcomes at serving time."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from . import lab_early_quotes as q
from .core import HOME, TON, digest, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_first15_quotes"
PLAN = "607c623af9e95352a8c60e5419ee6f0123e9213fa0318d7d1f181508888ea903"
STAKES = q.AMOUNTS
KEYS = q.AMOUNT_KEYS
AGE = 15
LIMIT = 64_000_000


def project(launch, events):
    """Validated events only. Never accept a longer sequence as a +15 prefix."""
    t0 = launch["activation_utc"]
    require(
        all(t0 <= e["event_utc"] < t0 + AGE for e in events), "Observation escaped the +15 boundary"
    )
    x, _, offered = q.features.e.inputs(launch, events, AGE, "relative")
    state = q.ENGINE.state({"launch": launch, "events": events})
    fee = state["parameters"]["base_fee_bps"]
    require(
        state["graduated_60s"] == x["graduated_60s"] and fee == x["base_fee_bps"],
        "Different +15 states",
    )
    shared = q.features.strict.domain.vector(x, q.MARKET_COLUMNS)
    group = 0 if x["buyers"] == 0 else 1 if x["buyers"] < 5 else 2
    cells = {str(stake): q._quote(state, stake, fee, shared, group) for stake in STAKES}
    require((cells[str(TON)] is not None) == offered, "Wrong canonical quote eligibility")
    return cells


def quotes(payload):
    e = q.features.e
    e.boundary(payload)
    _, available = e._header(payload)
    require(available in e.AGES and available >= AGE, "Use a closed prefix of at least 15s")
    prefix = e.truncate(payload, AGE) if available > AGE else payload
    launch, events, age = e._validated(prefix)
    require(age == AGE, "Clock mismatch")
    return project(launch, events)


def design():
    from . import lab_first15_source as d

    spec = read(BASE / "plan.json", PLAN)
    q.plan()
    require(
        spec["historical_only"] is True
        and spec["execution_allowed"] is False
        and spec["network_requests"] == 0
        and spec["age"] == AGE
        and tuple(spec["amounts"]) == STAKES
        and spec["minutes"] == q.SOURCE.SEAL
        and spec["comparison_plan"] == d.PLAN
        and spec["cost"] == q.COST
        and tuple(spec["cap"]) == q.CAP
        and all(
            spec["modules"][v.__name__] == digest(v.__file__)
            for v in (q, q.SOURCE, q.features, q.features.strict, q.ENGINE, q.features.e, d)
        ),
        "Changed early labels or quote algorithm",
    )
    return spec


def generate(spec):
    from . import lab_first15_source as d

    archived = d.load(expected=spec["comparison"])
    counts = {z: Counter() for z in KEYS}
    tape = bytearray()
    anchors = 0
    last = 0
    for row in q.SOURCE.minutes():
        key = sha256(row["jetton"].upper().encode()).hexdigest()
        require(key in archived and q._scope(row["t0"], last), "Invalid order or roster")
        last = row["t0"]
        check = archived.pop(key)
        launch, events = q.SOURCE.restore(row, AGE)
        cells = project(launch, events)
        core = q.observation(cells[str(TON)])
        require(
            row["t0"] == check["t0"] and core == check["features"]["15"],
            "Different 1 TON canonical observation",
        )
        anchors += int(core is not None)
        for z, card in cells.items():
            counts[z]["missing"] += int(card is None)
            if card is None:
                continue
            counts[z]["offered"] += 1
            counts[z]["blocked"] += int(card["blocked"])
            counts[z]["visible"] += int(card["visible"])
            counts[z]["unblocked_not_visible"] += int(not card["blocked"] and not card["visible"])
        tape.extend(encode([key, last, q._pack(cells)]))
    require(
        not archived
        and anchors == 14321
        and all(
            group["offered"] + group["missing"] == spec["launches"] for group in counts.values()
        ),
        "Omitted original launch or unexpected 1 TON source",
    )
    return bytes(tape), {
        "plan": PLAN,
        "historical_only": True,
        "execution_allowed": False,
        "network_requests": 0,
        "age": AGE,
        "source": q.SOURCE.SEAL,
        "n": spec["launches"],
        "amounts": list(STAKES),
        "quote_counts": counts,
        "one_ton_parity": {
            "eligible": anchors,
            "absent": spec["launches"] - anchors,
            "identical_raw_fields": anchors * len(q.COLUMNS),
        },
        "market_columns": list(q.COLUMNS),
        "price_columns": list(q.PRICE_COLUMNS),
    }


def load(*, expected):
    q._pin(expected)
    spec = design()
    seal = read(BASE / "seal.json", expected)
    doc = read(BASE / "report.json", seal["report"])
    raw = unzip(BASE / "rows.jsonl.gz", LIMIT)
    require(
        seal["code"] == digest(__file__)
        and seal["plan"] == doc["plan"] == PLAN
        and seal["execution_allowed"] is doc["execution_allowed"] is False
        and seal["rows"] == sha256(raw).hexdigest(),
        "Untrusted quote panel",
    )
    notes = {}
    previous = 0
    for wire in raw.splitlines():
        key, t0, packed = json.loads(wire)
        require(key not in notes and q._scope(t0, previous), "Duplicate or late quote")
        notes[key] = (t0, q._unpack(packed))
        previous = t0
    require(len(notes) == doc["n"] == spec["launches"], "Incomplete quote panel")
    return notes


def deliver(build, expected):
    from ton_ml_window import save

    spec = design()
    dest = BASE / "seal.json"
    if build:
        require(not dest.exists(), "Already sealed")
    else:
        q._pin(expected)
        read(dest, expected)
    rows, report = generate(spec)
    body = encode(report, pretty=True)
    seal = {
        "plan": PLAN,
        "code": digest(__file__),
        "execution_allowed": False,
        "report": sha256(body).hexdigest(),
        "source": q.SOURCE.SEAL,
        "comparison": spec["comparison"],
        "rows": sha256(rows).hexdigest(),
    }
    require(len(rows) < LIMIT, "Oversized quote panel")
    if build:
        save(BASE / "rows.jsonl.gz", gzip.compress(rows, mtime=0))
        save(BASE / "report.json", body)
        save(dest, encode(seal, pretty=True))
    require(
        read(dest, expected) == seal
        and (BASE / "report.json").read_bytes() == body
        and unzip(BASE / "rows.jsonl.gz", LIMIT) == rows,
        "Non-reproducible quotes",
    )
    load(expected=digest(dest))
    return digest(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    flags = cli.add_mutually_exclusive_group(required=True)
    flags.add_argument("--build", action="store_true")
    flags.add_argument("--verify", metavar="SHA256")
    args = cli.parse_args()
    print(deliver(args.build, args.verify))
