"""Publish causal +30/+60 price features for four hypothetical amounts."""

from __future__ import annotations

import argparse
import gzip
import math
import re
from collections import Counter
from hashlib import sha256

from . import lab_early_features as features
from .core import HOME, ROOT, TON, digest, encode, read, require, utc
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_early_quotes"
PLAN = "a29a772f3e0f7c4c77fdfc4b813a362f57ebfee2723d677d124fba56028265c5"
SCHEMA = "ton-lab-early-quotes-1"
ARCHIVE = "quotes.jsonl.gz"
MAX_RAW = 96_000_000
STOP = "2026-12-28T00:00:00Z"
CUTOFF = utc(STOP[:10])
AGES = (30, 60)
AMOUNTS = (TON // 10, TON // 2, TON, 2 * TON)
AMOUNT_KEYS = tuple(map(str, AMOUNTS))
SOURCE = features.source
ENGINE = features.strict.entry_model
CAP = (105, 100)
COST = features.strict.COST
MARKET_COLUMNS = features.strict.multihead.COLUMNS
COLUMNS = features.COLUMNS
PRICE_COLUMNS = (
    "log_amount_ton",
    "entry_margin_log_bps",
    "flat_return_fraction",
    "stake_to_virtual_ton_reserve",
)
VECTOR_COLUMNS = (*COLUMNS, *PRICE_COLUMNS)
CELL_FIELDS = features.OBS_FIELDS | {"min_out", "quoted_out", "pricing"}


def plan():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["schema"] == SCHEMA
        and spec["source_minutes"] == SOURCE.SEAL
        and re.fullmatch(r"[0-9a-f]{64}", spec["comparison_quotes"])
        and tuple(spec["clock_seconds"]) == AGES
        and tuple(spec["amounts_nanoton"]) == AMOUNTS
        and tuple(spec["pricing_columns"]) == PRICE_COLUMNS
        and len(MARKET_COLUMNS) == 36
        and COLUMNS[: len(MARKET_COLUMNS)] == MARKET_COLUMNS
        and len(COLUMNS) == 40
        and spec["cap_bps"] == (CAP[0] - CAP[1]) * 100 == features.strict.CAP
        and spec["pair_cost_nanoton"] == COST == ENGINE.c.COST
        and spec["launches"] == features.ROWS
        and spec["before_utc"] == STOP
        and spec["execution_allowed"] is False
        and spec["network_requests"] == 0
        and all(
            digest(ROOT / "tonml" / (name + ".py")) == sha
            for name, sha in spec["source_code"].items()
        ),
        "Changed early amount quote registration",
    )
    return spec


def _quote(state, amount, fee, shared, group):
    offered, a, b, credit, limits = ENGINE.context(state, amount, (CAP,))
    if not offered:
        return None
    ((needed, visible, blocked),) = limits
    quantity = a * credit // (b + credit)
    gross_exit = (b + credit) * quantity // a
    net = gross_exit * 10000 // (10000 + fee) - amount - COST
    require(
        0 < quantity < a
        and needed > 0
        and visible == (quantity >= needed)
        and not (visible and blocked)
        and 0 <= gross_exit <= credit
        and -amount - COST <= net <= -COST,
        "Invalid integer entry quote or stationary proceeds",
    )
    # Multiplication stays in integer nanoton/raw-jetton units until the final ratio.
    margin = 10000 * math.log(quantity * b * CAP[0] / (a * amount * CAP[1]))
    pricing = math.log(amount / TON), margin, net / amount, amount / b
    require(all(map(math.isfinite, pricing)), "Nonfinite continuous pricing term")
    compress = features.strict.compress
    terms = (
        math.log(b / TON),
        compress(margin),
        float(visible),
        compress(-net * 10000 / amount),
    )
    return {
        "raw": (*shared, *terms),
        "visible": visible,
        "blocked": blocked,
        "min_out": needed,
        "quoted_out": quantity,
        "net": net,
        "slot": int(visible) * 6 + int(fee == 300) * 3 + group,
        "pricing": pricing,
    }


def _project(launch, events, age):
    require(
        type(age) is int and age in AGES, "Use only a closed 30- or 60-second slice"
    )
    x, _, canonical_offered = features.e.inputs(launch, events, age, "relative")
    state = ENGINE.state({"launch": launch, "events": events})
    fee = state["parameters"]["base_fee_bps"]
    require(
        state["graduated_60s"] == x["graduated_60s"] and fee == x["base_fee_bps"],
        "Feature state and quote state disagree",
    )
    shared = features.strict.domain.vector(x, MARKET_COLUMNS)
    group = 0 if x["buyers"] == 0 else 1 if x["buyers"] < 5 else 2
    quotes = {
        str(amount): _quote(state, amount, fee, shared, group) for amount in AMOUNTS
    }
    require(
        (quotes[str(TON)] is not None) == canonical_offered,
        "The 1 TON quote disagrees with the canonical endpoint",
    )
    return quotes


def project(payload):
    """Project an explicitly closed wire prefix at its stated 30- or 60-second age."""
    features.e.boundary(payload)
    launch, events, age = features.e._validated(payload)
    return _project(launch, events, age)


def observe_minute(row, age):
    """Project a compact archive record without consuming events at or after age."""
    require(
        type(age) is int and age in AGES, "Use only a 30- or 60-second archive slice"
    )
    launch, events = SOURCE.restore(row, age)
    return _project(launch, events, age)


def observation(cell):
    """Return the raw 40 and canonical metadata accepted by the early quote study."""
    return features.check_observation(
        None if cell is None else {name: cell[name] for name in features.OBS_FIELDS}
    )


def vector(cell):
    """Return the 40 market/entry terms followed by the four continuous pricing terms."""
    return None if cell is None else (*cell["raw"], *cell["pricing"])


def _pack(quotes):
    n = len(MARKET_COLUMNS)
    shared = None
    amounts = {}
    for key, cell in quotes.items():
        amounts[key] = None
        if cell is None:
            continue
        market = cell["raw"][:n]
        require(
            shared is None or market == shared,
            "Amount dependence in shared market fields",
        )
        shared = market
        amounts[key] = dict(cell, raw=cell["raw"][n:])
    return {"shared_raw": shared, "amounts": amounts}


def _unpack(packed):
    require(
        type(packed) is dict and packed.keys() == {"shared_raw", "amounts"},
        "Invalid quote slice fields",
    )
    shared, amounts = packed["shared_raw"], packed["amounts"]
    require(
        type(amounts) is dict and amounts.keys() == set(AMOUNT_KEYS),
        "Wrong quote amounts",
    )
    if all(cell is None for cell in amounts.values()):
        require(shared is None, "Unexpected market fields without any quote")
        return amounts
    require(
        type(shared) is list and len(shared) == len(MARKET_COLUMNS),
        "Wrong shared vector",
    )
    result = {}
    for amount in AMOUNTS:
        key = str(amount)
        cell = amounts[key]
        if cell is None:
            result[key] = None
            continue
        require(
            type(cell) is dict
            and cell.keys() == CELL_FIELDS
            and type(cell["raw"]) is list
            and len(cell["raw"]) == len(COLUMNS) - len(MARKET_COLUMNS),
            "Wrong amount-specific fields",
        )
        pricing = cell["pricing"]
        require(
            type(pricing) is list
            and len(pricing) == len(PRICE_COLUMNS)
            and all(type(value) is float and math.isfinite(value) for value in pricing)
            and pricing[0] == math.log(amount / TON)
            and type(cell["net"]) is int
            and -amount - COST <= cell["net"] <= -COST
            and pricing[2] == cell["net"] / amount
            and pricing[3] > 0
            and type(cell["min_out"]) is type(cell["quoted_out"]) is int
            and 0 < cell["min_out"]
            and 0 < cell["quoted_out"]
            and cell["visible"] is (cell["quoted_out"] >= cell["min_out"]),
            "Wrong continuous term or quote metadata",
        )
        result[key] = dict(cell, raw=(*shared, *cell["raw"]), pricing=tuple(pricing))
        observation(result[key])
    return result


def _scope(t0, previous):
    return type(t0) is int and previous <= t0 < CUTOFF and SOURCE.allowed(t0)


def replay(spec):
    """Generate from exactly the sealed outcome-free minute and quote-only sources."""
    compare = features.load(expected=spec["comparison_quotes"])
    counts = {str(age): {key: Counter() for key in AMOUNT_KEYS} for age in AGES}
    parity = {str(age): Counter() for age in AGES}
    seen = set()
    raw = bytearray()
    last_t0 = 0
    for row in SOURCE.minutes():
        key = sha256(row["jetton"].upper().encode()).hexdigest()
        t0 = row["t0"]
        require(
            key not in seen
            and key in compare
            and t0 == compare[key]["t0"]
            and _scope(t0, last_t0),
            "Changed launch population, chronology or quote-reference key",
        )
        seen.add(key)
        last_t0 = t0
        result = {"key": key, "t0": t0}
        for age in AGES:
            label = str(age)
            quotes = observe_minute(row, age)
            canonical = observation(quotes[str(TON)])
            require(
                canonical == compare[key][label],
                "The 1 TON parity check failed: " + key[:12],
            )
            parity[label]["quoted"] += canonical is not None
            parity[label]["absent"] += canonical is None
            parity[label]["identical_raw_values"] += len(COLUMNS) if canonical else 0
            for amount, cell in quotes.items():
                counter = counts[label][amount]
                counter["absent"] += cell is None
                counter["quoted"] += cell is not None
                if cell is not None:
                    counter["blocked"] += cell["blocked"]
                    counter["visible"] += cell["visible"]
                    counter["not_visible_unblocked"] += (
                        not cell["blocked"] and not cell["visible"]
                    )
            result[label] = _pack(quotes)
        raw.extend(encode(result))
    require(len(seen) == len(compare) == spec["launches"], "Wrong source population")
    return bytes(raw), {
        "schema": SCHEMA,
        "plan": PLAN,
        "n": len(seen),
        "source": SOURCE.SEAL,
        "comparison_quotes": spec["comparison_quotes"],
        "clock_seconds": list(AGES),
        "amounts_nanoton": list(AMOUNTS),
        "cap_bps": spec["cap_bps"],
        "pair_cost_nanoton": COST,
        "raw_columns": list(COLUMNS),
        "pricing_columns": list(PRICE_COLUMNS),
        "quote_counts": counts,
        "one_ton_parity": parity,
        "execution_allowed": False,
        "network_requests": 0,
    }


def _pin(expected):
    require(
        type(expected) is str and re.fullmatch(r"[0-9a-f]{64}", expected),
        "Use the external quote seal SHA-256",
    )


def load(*, expected):
    """Read the pinned quote panel as launch SHA -> clock -> integer-nanoton amount key."""
    _pin(expected)
    spec = plan()
    seal = read(BASE / "seal.json", expected)
    report = read(BASE / "report.json", seal["report"])
    path = BASE / ARCHIVE
    require(
        seal["schema"] == report["schema"] == SCHEMA
        and seal["plan"] == report["plan"] == PLAN
        and seal["source"] == report["source"] == spec["source_minutes"]
        and seal["code"] == digest(__file__)
        and seal["rows"] == report["n"] == spec["launches"]
        and report["comparison_quotes"] == spec["comparison_quotes"]
        and tuple(report["raw_columns"]) == COLUMNS
        and tuple(report["pricing_columns"]) == PRICE_COLUMNS
        and seal["execution_allowed"] is report["execution_allowed"] is False
        and digest(path) == seal["archive"],
        "Changed early amount quote publication",
    )
    raw = unzip(path, MAX_RAW)
    require(sha256(raw).hexdigest() == seal["quotes"], "Changed quote payload")
    result = {}
    last_t0 = 0
    for line in raw.splitlines():
        row = decode(line)
        require(
            row.keys() == {"key", "t0", "30", "60"}
            and type(row["key"]) is str
            and re.fullmatch(r"[a-f0-9]{64}", row["key"])
            and row["key"] not in result
            and _scope(row["t0"], last_t0),
            "Invalid, duplicate or out-of-scope quote row",
        )
        last_t0 = row["t0"]
        result[row["key"]] = dict(
            t0=last_t0, **{str(age): _unpack(row[str(age)]) for age in AGES}
        )
    require(len(result) == spec["launches"], "Wrong quote population")
    return result


def deliver(*, build=False, expected=None):
    spec = plan()
    marker = BASE / "seal.json"
    files = BASE / ARCHIVE, BASE / "report.json", marker
    if build:
        require(
            not any(path.exists() for path in files),
            "Quote publication already started",
        )
    else:
        _pin(expected)
        require(
            read(marker, expected)["plan"] == PLAN, "Wrong quote plan in existing seal"
        )
    raw, report = replay(spec)
    require(len(raw) <= MAX_RAW, "Quote archive exceeds the loader limit")
    archive, body = gzip.compress(raw, 5, mtime=0), encode(report, pretty=True)
    seal = {
        "schema": SCHEMA,
        "plan": PLAN,
        "source": SOURCE.SEAL,
        "code": digest(__file__),
        "rows": spec["launches"],
        "quotes": sha256(raw).hexdigest(),
        "archive": sha256(archive).hexdigest(),
        "report": sha256(body).hexdigest(),
        "execution_allowed": False,
    }
    if build:
        for path, data in zip(
            files, (archive, body, encode(seal, pretty=True)), strict=True
        ):
            with path.open("xb") as file:
                file.write(data)
        expected = digest(marker)
    require(
        read(marker, expected) == seal
        and report == read(files[1], seal["report"])
        and files[0].read_bytes() == archive,
        "Early amount quote replay changed",
    )
    load(expected=expected)
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", metavar="SEAL")
    args = cli.parse_args()
    print(deliver(build=args.build, expected=args.verify))
