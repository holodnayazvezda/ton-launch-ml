"""Causal R1 participant experience at the first 30 and 60 observed seconds."""

from __future__ import annotations

import argparse
import gzip
import math
import re
from collections import Counter
from hashlib import sha256
from struct import pack

from . import earliness as e
from . import earliness_data as source
from . import lab_early_features as early
from . import participants as people
from . import pulse_memory as mem
from . import pulse_memory_data as inputs
from . import trigger_net_data as r1
from .core import END, HOME, ROOT, digest, encode, read, require
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_early_memory"
PLAN = "55e746df7930b5ddd23fefe1ba3e3433fd6c785fdf9104b87d8595bbc84d548a"
AGES = early.AGES
COLUMNS = mem.columns("experience")
ROWS = early.ROWS
R1_ROWS = early.R1_ROWS
TABLE = "features.jsonl.gz"
MAX_RAW = 32_000_000
WIRE_ROW = frozenset(("key", "t0", "factory_utc", "history_until", "30", "60"))


def plan():
    p = read(BASE / "plan.json", PLAN)
    _, release = mem.release()
    compact = read(e.BASE / "minutes.json", source.SEAL)
    require(
        p["raw_minutes_plan"] == e.PLAN == compact["plan"]
        and p["compact_minutes"] == source.SEAL
        and p["raw_minutes_sha256"] == compact["original_prefixes_sha256"]
        and p["memory"] == mem.SEAL
        and p["marks_sha256"] == release["files"]["fits/marks.json"]
        and p["r1"] == r1.m.SEAL
        and tuple(p["ages"]) == AGES
        and p["population"] == ROWS and p["r1_population"] == R1_ROWS
        and p["features"] == len(COLUMNS) == 16
        and p["maturity_seconds"] == END and p["factory_lag_seconds"] == mem.LAG
        and p["daily_trail_days"] == mem.TRAIL // mem.DAY
        and p["max_online_staleness_seconds"] == 2 * mem.DAY
        and p["execution_allowed"] is release["execution_allowed"] is False
        and p["network_requests"] == 0
        and all(digest(ROOT / "tonml" / (name + ".py")) == sha for name, sha in p["source_code"].items()),
        "Changed early participant feature contract",
    )
    return p


def _wire_identity(payload):
    launch, events, age = e._validated(payload)
    require(age in AGES, "Use only a closed 30- or 60-second slice")
    identity = people.interaction(
        launch, [dict(event, account=event["account"].upper()) for event in events]
    )
    require(
        identity["t0"] == launch["activation_utc"]
        and identity["jetton"] == launch["account"] and identity["issuer"] == people.tag(launch["request_sender"]),
        "Mismatched wallet or Factory identity",
    )
    return identity


def _identity_at(payload, age):
    require(type(age) is int and age in AGES, "Use only a 30- or 60-second archive slice")
    return _wire_identity(e.truncate(payload, age))


def _vector(values):
    require(
        type(values) in (tuple, list) and len(values) == len(COLUMNS)
        and all(type(v) in (float, int) and math.isfinite(v) for v in values),
        "Invalid participant experience vector",
    )
    return tuple(values)


def _experience(identity, history):
    values, flags = history.describe(identity)
    return _vector(values["experience"]), flags


def project(payload, history, *, factory_utc=None):
    """Project a closed public prefix with a separately verified, materialized Timeline."""
    e.boundary(payload)
    identity = _wire_identity(payload)
    t0 = identity["t0"]
    require(isinstance(history, mem.Timeline), "Use a trusted pulse_memory.Timeline")
    cut = mem.midnight(t0)
    require(0 < history.until <= cut and t0 - history.until <= 2 * mem.DAY, "Participant history out of range")
    context = history.context()
    maturity = context["last_available"]
    require(
        context["until"] == history.until and (maturity is None or maturity <= history.until),
        "Unclosed participant history",
    )
    if factory_utc is not None:
        require(type(factory_utc) is int and cut < factory_utc <= t0, "Factory time is outside the R1 clock")
    return _experience(identity, history)[0]


def _same_bits(a, b):
    return pack(">16d", *_vector(a)) == pack(">16d", *_vector(b))


def raw_identities(p):
    source_digest = sha256()
    output = {}
    for payload in source.raw_minutes():
        short = _identity_at(payload, 30)
        minute = _wire_identity(payload)
        require(
            (short["t0"], short["jetton"], short["issuer"])
            == (minute["t0"], minute["jetton"], minute["issuer"])
            and short["external"] <= minute["external"]
            and short["turnover"] <= minute["turnover"],
            "The 30-second prefix extends beyond its original minute",
        )
        key = minute["jetton"]
        require(key not in output and source.allowed(minute["t0"]), "Repeated or protected raw minute")
        output[key] = (short, minute)
        source_digest.update(encode(payload))
    require(
        len(output) == ROWS and source_digest.hexdigest() == p["raw_minutes_sha256"],
        "Archived wire identities differ from the pinned original minutes",
    )
    return output


def history_and_reference(p):
    folder, seal = mem.release()
    history_rows, signature, pairs, indices = inputs.load()
    require(
        signature == read(folder / "fits/inputs.json", seal["files"]["fits/inputs.json"])
        and indices == read(folder / "fits/marks.json", p["marks_sha256"])
        and len(pairs) == R1_ROWS,
        "Changed original R1 history or marks",
    )
    refs = {r["jetton"].upper(): r for r in history_rows if r["domain"] == "v31"}
    require(len(refs) == R1_ROWS, "Missing participant-source reference")
    return mem.Timeline(pairs), refs


def parity_r1(rows, features):
    by_key = {r["key"]: r for r in rows}
    eligible = {key for key, row in features.items() if row["60"] is not None}
    n = 0
    for current in r1.archive():
        key = current["key"]
        stored = by_key[key]
        require(
            key in eligible and stored["t0"] == current["t0"]
            and _same_bits(stored["60"], current["memory"])
            and _same_bits(stored["60"], current["inputs"][-len(COLUMNS):]),
            "Different R1 experience vector: " + key[:12],
        )
        eligible.remove(key)
        n += 1
    require(n == R1_ROWS and not eligible, "Changed R1 verification roster")
    return dict(compared=n, identical_float64_values=n * len(COLUMNS), unmatched=0)


def replay(p):
    identity_by_key = raw_identities(p)
    features = early.load(expected=p["early_features"])
    factories = {a.upper(): clock for a, clock in inputs.requests().items()}
    archive = {a["jetton"].upper(): a for a in people.interactions()}
    require(
        identity_by_key.keys() == factories.keys() == archive.keys()
        and len(features) == ROWS,
        "Minute, Factory and participant populations differ",
    )
    history, refs = history_and_reference(p)
    published, counts = [], Counter()
    coverage = {str(k): Counter() for k in AGES}
    current_day_members = set()
    minimum_gap = None
    maximum_maturity = 0
    schedule = sorted(identity_by_key.items(), key=lambda item: (item[1][1]["t0"], item[0]))
    for jetton, identities in schedule:
        short, minute = identities
        expected = archive[jetton]
        canonical = dict(expected, jetton=expected["jetton"].upper())
        require(
            minute == {k: canonical[k] for k in minute},
            "Original first-minute creator/buyer identity differs: " + jetton[:12],
        )
        t0, factory = factories[jetton]
        cut = mem.midnight(t0)
        key = sha256(jetton.encode()).hexdigest()
        feature = features[key]
        require(
            t0 == short["t0"] == minute["t0"] == feature["t0"]
            and cut < factory <= t0 < mem.domain.FINAL,
            "Unknown or late Factory clock",
        )
        if history.until != cut:
            history.advance(cut)
            maturity = history.context()["last_available"]
            require(maturity is None or maturity <= cut, "Admitted immature donor")
            maximum_maturity = max(maximum_maturity, maturity or 0)
            current_day_members = {record["jetton"].upper() for record, _ in history.long.items}
            counts["history_cutoffs"] += 1
        require(jetton not in current_day_members, "Current launch leaked into the participant history")
        minimum_gap = factory - cut if minimum_gap is None else min(minimum_gap, factory - cut)
        record = dict(key=key, t0=t0, factory_utc=factory, history_until=cut)
        for age, identity in zip(AGES, identities, strict=True):
            name = str(age)
            record[name], flags = _experience(identity, history)
            stat = coverage[name]
            stat["with_external_buyers"] += flags["buyers"] > 0
            stat["known_creator"] += flags["known"]
            stat["known_buyer"] += flags["buyer_seen"]
            stat["truncated_buyer_basket"] += flags["truncated"]
            stat["even_if_no_quote"] += feature[name] is None
        require(record["30"][:3] == record["60"][:3], "A buyer changed creator experience")
        reference = refs.pop(jetton, None)
        if feature["60"] is not None:
            require(
                reference is not None and reference["t0"] == t0
                and reference["prior_cut"] == cut and reference["factory_time"] == factory
                and _same_bits(record["60"], reference["memory"]["experience"]),
                "The 60-second experience differs from its original participant source",
            )
        else:
            require(reference is None, "A withheld R1 market quote leaked membership")
        counts["changed_experience"] += not _same_bits(record["30"], record["60"])
        counts["changed_basket"] += short["buyers"] != minute["buyers"]
        counts["early_only_quote"] += feature["30"] is not None and feature["60"] is None
        published.append(record)
    require(not refs and len(published) == ROWS, "Incomplete memory feature join")
    report = dict(
        plan=PLAN, n=ROWS, columns=list(COLUMNS), coverage=coverage,
        raw_minute_identity_matches=ROWS, factory_clock_checks=ROWS, min_factory_after_history_s=minimum_gap,
        latest_history_maturity=maximum_maturity, r1_parity=parity_r1(published, features),
        execution_allowed=False, network_requests=0, **counts
    )
    return b"".join(map(encode, published)), report


def load(*, expected=None):
    """Read sealed features without touching the event, actor or outcome archives."""
    p = plan()
    seal = read(BASE / "seal.json", expected)
    report = read(BASE / "report.json", seal["report"])
    path = BASE / TABLE
    require(
        seal["plan"] == report["plan"] == PLAN
        and seal["code"] == digest(__file__)
        and seal["early_features"] == p["early_features"]
        and seal["rows"] == report["n"] == ROWS
        and tuple(report["columns"]) == COLUMNS
        and seal["execution_allowed"] is report["execution_allowed"] is False
        and digest(path) == seal["archive"],
        "Changed early memory publication",
    )
    raw = unzip(path, MAX_RAW)
    require(sha256(raw).hexdigest() == seal["features"], "Altered participant feature table")
    records = {}
    for line in raw.splitlines():
        r = decode(line)
        require(
            r.keys() == WIRE_ROW and type(r["key"]) is str and re.fullmatch(r"[a-f0-9]{64}", r["key"])
            and r["key"] not in records
            and type(r["t0"]) is type(r["factory_utc"]) is type(r["history_until"]) is int
            and source.allowed(r["t0"])
            and r["history_until"] == mem.midnight(r["t0"]) < r["factory_utc"] <= r["t0"],
            "Invalid, duplicate or untrusted participant row",
        )
        key = r.pop("key")
        records[key] = dict(r, **{str(k): _vector(r[str(k)]) for k in AGES})
    require(len(records) == ROWS, "Incomplete early memory archive")
    return records


def deliver(*, build=False, expected=None):
    p = plan()
    marker = BASE / "seal.json"
    if build:
        require(not any((BASE / name).exists() for name in (TABLE, "report.json", "seal.json")),
                "The participant feature archive already exists")
    else:
        require(type(expected) is str and len(expected) == 64 and read(marker, expected)["plan"] == PLAN,
                "Use the external early memory seal")
    raw, report = replay(p)
    body = encode(report, pretty=True)
    archive = gzip.compress(raw, 6, mtime=0)
    seal = dict(
        plan=PLAN, early_features=p["early_features"], code=digest(__file__), rows=ROWS,
        features=sha256(raw).hexdigest(), archive=sha256(archive).hexdigest(),
        report=sha256(body).hexdigest(), execution_allowed=False,
    )
    if build:
        for path, data in (
            (BASE / TABLE, archive), (BASE / "report.json", body), (marker, encode(seal, pretty=True))
        ):
            with path.open("xb") as file:
                file.write(data)
    require(
        read(marker, expected) == seal and report == read(BASE / "report.json", seal["report"])
        and (BASE / TABLE).read_bytes() == archive,
        "Participant feature replay changed",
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
