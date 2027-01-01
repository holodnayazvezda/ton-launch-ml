"""Publish the same causal 40-feature quote observation at +30 and +60 seconds."""

from __future__ import annotations

import argparse
import gzip
import math
import re
from collections import Counter
from hashlib import sha256

from . import earliness as e
from . import earliness_data as source
from . import strict_probability as strict
from . import trigger_net_data as r1_data
from .core import HOME, ROOT, TON, digest, encode, read, require
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_early_features"
PLAN = "e4b29924e2dc27d1fdb0d621e422572af99d09907f289de6b3fee9a6b155ddbc"
AGES = (30, 60)
COLUMNS = strict.FEATURES
OBS_FIELDS = frozenset(("raw", "visible", "blocked", "net", "slot"))
FEATURES = "features.jsonl.gz"
MAX_RAW = 64_000_000
ROWS = 14329
R1_ROWS = 14315


def plan():
    p = read(BASE / "plan.json", PLAN)
    require(
        p["minutes"] == source.SEAL
        and p["archive"] == e.PLAN
        and p["r1"] == r1_data.m.SEAL
        and p["strict"] == strict.SEAL
        and tuple(p["ages"]) == AGES
        and p["n_source"] == ROWS
        and p["n_r1"] == R1_ROWS
        and p["n_features"] == len(COLUMNS) == 40
        and not {"no_entry", "graduated_60s"} & set(COLUMNS)
        and p["stake_nanoton"] == TON
        and p["cap_bps"] == strict.CAP == 500
        and p["timing"] == "relative"
        and p["network_requests"] == 0
        and p["execution_allowed"] is False
        and all(digest(ROOT / "tonml" / (name + ".py")) == sha for name, sha in p["source_code"].items()),
        "Changed early feature contract",
    )
    return p


def _observe(launch, events, age):
    require(type(age) is int and age in AGES, "Use only a closed 30- or 60-second slice")
    x, ref, offered = e.inputs(launch, events, age, "relative")
    state = strict.entry_model.state({"launch": launch, "events": events})
    require(
        int(state["graduated_60s"]) == int(x["graduated_60s"])
        and offered == strict.entry_model.c.eligible(state, TON),
        "Minute features and the 1 TON quote read different endpoints",
    )
    if not offered:
        return None
    if not ref:
        # A 0.1 TON buy can round to zero even when the 1 TON buy is available.
        require(x["no_entry"] and not x["graduated_60s"], "Unavailable quote with a live state")
        x = dict(x, no_entry=0)
    return strict.before(x, state)


def observe_minute(row, age):
    """Observe one age of a sealed compact record, filtering before reading event details."""
    require(type(age) is int and age in AGES, "Use only a 30- or 60-second archive slice")
    launch, events = source.restore(row, age)
    return _observe(launch, events, age)


def project(payload):
    """Return one observation from a validated, explicitly closed public prefix."""
    e.boundary(payload)
    launch, events, age = e._validated(payload)
    return _observe(launch, events, age)


def check_observation(o):
    if o is None:
        return None
    require(type(o) is dict and o.keys() == OBS_FIELDS, "Unexpected observation fields")
    raw = o["raw"]
    require(
        type(raw) in (tuple, list)
        and len(raw) == len(COLUMNS)
        and all(type(v) in (float, int) and math.isfinite(v) for v in raw)
        and type(o["visible"]) is type(o["blocked"]) is bool
        and not (o["visible"] and o["blocked"])
        and type(o["net"]) is int
        and type(o["slot"]) is int
        and 0 <= o["slot"] < 12
        and (o["slot"] >= 6) is o["visible"]
        and raw[COLUMNS.index("visible")] == int(o["visible"]),
        "Invalid quote observation or feature values",
    )
    return dict(o, raw=tuple(raw))


def r1_parity(rows):
    rows_by_key = {r["key"]: r for r in rows}
    minute = {r["key"] for r in rows if r["60"] is not None}
    checked = 0
    for r in r1_data.archive():
        key = r["key"]
        stored = rows_by_key[key]
        before = stored["60"]
        require(
            key in minute
            and r["t0"] == stored["t0"]
            and before == r["obs"]
            and before["raw"] == r["inputs"][:len(COLUMNS)],
            "The 60-second quote observation differs from R1: " + key[:12],
        )
        minute.remove(key)
        checked += 1
    require(
        not minute and checked == R1_ROWS
        and sum(r["60"] is None for r in rows) == ROWS - R1_ROWS,
        "The 60-second R1 eligibility set differs",
    )
    return dict(joined=checked, unmatched_quoted=0, null=ROWS - checked, identical_raw_values=checked * len(COLUMNS),
                identical_quote_metadata=checked)


def coverage(rows):
    def cover(label):
        counts = Counter()
        for r in rows:
            o = r[label]
            counts["absent"] += o is None
            if o is None:
                continue
            counts["quoted"] += 1
            counts["blocked"] += o["blocked"]
            counts["visible"] += o["visible"]
            counts["currently_not_visible_unblocked"] += not o["blocked"] and not o["visible"]
        return dict(counts)

    intervals = {
        "quoted_at_both": sum(r["30"] is not None and r["60"] is not None for r in rows),
        "quoted_only_at_30": sum(r["30"] is not None and r["60"] is None for r in rows),
        "quoted_only_at_60": sum(r["30"] is None and r["60"] is not None for r in rows),
        "null_at_both": sum(r["30"] is None and r["60"] is None for r in rows),
    }
    return dict(quoted_by_age={str(age): cover(str(age)) for age in AGES}, intersection=intervals)


def replay():
    rows = []
    seen = set()
    for source_row in source.minutes():
        key = sha256(source_row["jetton"].upper().encode()).hexdigest()
        require(key not in seen, "Duplicate canonical address key")
        seen.add(key)
        result = {str(age): check_observation(observe_minute(source_row, age)) for age in AGES}
        rows.append(dict(key=key, t0=source_row["t0"], **result))
    require(len(rows) == ROWS, "Incomplete compact minute population")
    # Outcome-free material is complete before opening the historical R1 parity archive.
    parity = r1_parity(rows)
    report = dict(
        plan=PLAN, n=len(rows), clock=list(AGES), columns=list(COLUMNS), r1_parity=parity,
        network_requests=0, execution_allowed=False, **coverage(rows)
    )
    return b"".join(map(encode, rows)), report


def load(*, expected=None):
    """Read the checksummed feature panel without loading outcome or training files."""
    p = plan()
    seal = read(BASE / "seal.json", expected)
    report = read(BASE / "report.json", seal["report"])
    path = BASE / FEATURES
    require(
        seal["plan"] == report["plan"] == PLAN
        and seal["source"] == p["minutes"]
        and seal["code"] == digest(__file__)
        and seal["rows"] == report["n"] == ROWS
        and tuple(report["columns"]) == COLUMNS
        and seal["execution_allowed"] is report["execution_allowed"] is False
        and digest(path) == seal["archive"],
        "Changed early feature publication",
    )
    raw = unzip(path, MAX_RAW)
    require(sha256(raw).hexdigest() == seal["features"], "Altered feature payload")
    population = {}
    for line in raw.splitlines():
        row = decode(line)
        require(
            row.keys() == {"key", "t0", "30", "60"}
            and type(row["key"]) is str
            and re.fullmatch(r"[a-f0-9]{64}", row["key"])
            and row["key"] not in population
            and type(row["t0"]) is int
            and source.allowed(row["t0"]),
            "Invalid, duplicate or out-of-scope feature row",
        )
        population[row["key"]] = dict(t0=row["t0"], **{str(k): check_observation(row[str(k)]) for k in AGES})
    require(
        len(population) == ROWS
        and sum(r["60"] is not None for r in population.values()) == R1_ROWS,
        "Wrong early feature population",
    )
    return population


def deliver(*, build=False, expected=None):
    p = plan()
    marker = BASE / "seal.json"
    if build:
        require(not any((BASE / name).exists() for name in (FEATURES, "report.json", "seal.json")),
                "Feature panel already exists")
    else:
        require(type(expected) is str and len(expected) == 64 and read(marker, expected)["plan"] == PLAN,
                "Use the external feature seal SHA-256")
    raw, report = replay()
    body = encode(report, pretty=True)
    archive = gzip.compress(raw, 6, mtime=0)
    seal = dict(
        plan=PLAN, source=p["minutes"], code=digest(__file__), rows=ROWS,
        features=sha256(raw).hexdigest(), archive=sha256(archive).hexdigest(), report=sha256(body).hexdigest(),
        execution_allowed=False,
    )
    if build:
        for path, data in (
            (BASE / FEATURES, archive), (BASE / "report.json", body), (marker, encode(seal, pretty=True))
        ):
            with path.open("xb") as file:
                file.write(data)
    require(
        read(marker, expected) == seal and report == read(BASE / "report.json", seal["report"])
        and (BASE / FEATURES).read_bytes() == archive,
        "Early feature replay changed",
    )
    load(expected=expected)
    return digest(marker)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", metavar="SEAL")
    args = cli.parse_args()
    print(deliver(build=args.build, expected=args.verify))
