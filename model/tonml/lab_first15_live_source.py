"""Rebuild +15/+30 scenario pairs on explicitly released local ton_day archives."""

from __future__ import annotations

import argparse
import gzip
import re
import time
from collections import Counter
from hashlib import sha256
from itertools import pairwise

from . import lab_amount_source as amount
from . import lab_early_source as early
from . import lab_first15_source as first
from .core import END, HOME, ROOT, TON, digest, encode, read, require
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_first15_live_source"
PLAN = "c486ec1edd7a1912c76b5f10673155293db81d35c4175166c8cb41f1a217f130"
SCHEMA = "ton-lab-first15-live-source-v1"
ROWS = "outcomes.jsonl.gz"
RAW_LIMIT = 4_000_000
WINDOWS = early.WINDOWS
SUPPLEMENTAL = (
    "20261229T230000Z_20261230T000000Z",
    "20261230T000000Z_20261230T060000Z",
    "20261230T060000Z_20261230T120000Z",
)
AGES = (15, 30)
CLOCKS = first.TIMES
LAWS = first.LAWS
PAIR = early.ep.portable.Pair


def design():
    spec = read(BASE / "plan.json", PLAN)
    historical = read(first.BASE / "seal.json", spec["pin_first15_source"])
    require(
        spec["schema"] == SCHEMA
        and spec["historical_test_only"] is historical["historical_only"] is True
        and spec["execution_allowed"] is historical["execution_allowed"] is False
        and spec["network_requests"] == 0
        and historical["plan"] == first.PLAN
        and historical["code"] == spec["source_code"]["tonml/lab_first15_source.py"]
        and spec["pin_early_clock"]
        == early.CLOCK_SEAL
        == historical["reference_clock_seal"]
        and tuple(spec["runtime_supplemental_only"]) == SUPPLEMENTAL
        and tuple(reference["window"] for reference in spec["archived_controls"])
        == WINDOWS
        and sum(reference["launches"] for reference in spec["archived_controls"]) == 165
        and spec["maturity_seconds"] == END
        and spec["stake_nanoton"] == TON
        and spec["cap_bps"] == early.clock.rb.CAP == 500
        and spec["round_trip_nanoton"] == early.clock.rb.COST
        and spec["solver_clock"] == list(early.clock.ORIGINAL)
        and spec["clocks"] == {str(age): list(CLOCKS[age]) for age in AGES}
        and all(
            digest(ROOT / path) == pin for path, pin in spec["source_code"].items()
        ),
        "Changed +15 released outcome registration",
    )
    return spec


def check_scope(window):
    require(
        type(window) is str and window in (*WINDOWS, *SUPPLEMENTAL),
        "This archive is outside the registered +15 release scope",
    )


def boundary(window, released, now_ns):
    """Apply the original boundary only after checking the exact registered name."""
    check_scope(window)
    return early.boundary(window, released, now_ns)


def _canonical(window, pins, ended):
    """Materialize the canonical +30/+60 and keep the exact source records for +15."""
    early.clock_release()
    if ended is not None:
        from .update import directory

        early.validate_boundary(directory(window), window, pins, ended)
    src = early.impact.src
    root, header, launches, events = src.load_window(window, pins)
    frozen, saved = early.prefixes(root, header)
    reference = early.references(root, header, launches, events, pins)
    anchors = early.trigger.paths(root, header, launches, events, dict(reference))
    paths = {}
    canonical = early.joined(
        amount.captured(
            early.source_paths(root, header, launches, events, reference, saved), paths
        ),
        anchors,
        frozen,
    )
    require(
        len(canonical)
        == len(paths)
        == header["count"]
        == len({row["jetton"] for row in canonical})
        and {row["jetton"] for row in canonical} == paths.keys(),
        "Incomplete canonical first-minute outcome archive",
    )
    return root, canonical, paths


def _replay_one(record, canonical, auditors, proofs, settlements, ties):
    path, clean, payout, _, _, frozen = record
    minute = early.minute_data.project(frozen)
    require(
        minute["jetton"] == canonical["jetton"] == path.signal["jetton"]
        and minute["t0"] == canonical["t0"] == path.signal["t0"]
        and minute["parameters"] == path.p,
        "Reconstructing +15 changed activation or ordinary curve",
    )
    payments = (
        early.ep.portable.evidence(path, clean, payout) if clean is not None else ()
    )
    row = {name: canonical[name] for name in ("jetton", "t0")}
    for age in AGES:
        label = str(age)
        pair, _, settlement, ranks = first.replay_age(
            path, clean, payout, payments, minute, age, auditors[age], proofs[label]
        )
        early.quote_parity(frozen, age, pair)
        row[label] = pair
        settlements[label][settlement] += 1
        ties[label].update(ranks)
    require(
        row["30"] == canonical["30"],
        "The +30 outcome pair differs from the original adapter",
    )
    return row


def _summary(rows):
    by_age = {}
    for age in map(str, AGES):
        by_age[age] = {}
        for i, law in enumerate(LAWS):
            outcomes = [row[age][i].outcome for row in rows]
            by_age[age][law] = {
                "status": Counter(o.status for o in outcomes),
                "eligible": sum(o.allowed for o in outcomes),
                "confirmed_lower20": sum(
                    o.low is not None and 5 * o.low >= TON for o in outcomes
                ),
                "confirmed_severe_loss": sum(
                    o.high is not None and 5 * o.high <= -TON for o in outcomes
                ),
                "ambiguous_entry": sum(o.allowed and o.entries > 1 for o in outcomes),
            }
    return by_age


def replay(window, spec, released):
    pins, ended = boundary(window, released, time.time_ns())
    fixed = next(
        (entry for entry in spec["archived_controls"] if entry["window"] == window),
        None,
    )
    if fixed is not None:
        require(pins == fixed["pins"], "Original fixed archive pins changed")
    root, canonical, paths = _canonical(window, pins, ended)
    fingerprint = sha256(b"".join(encode(row) for row in canonical)).hexdigest()
    if fixed is not None:
        require(
            len(canonical) == fixed["launches"]
            and fingerprint == fixed["early_source_30_60_sha256"],
            "The original +30/+60 historical control changed",
        )
    auditors = {age: first.adapter.physical_oracle(CLOCKS[age]) for age in AGES}
    proofs = {str(age): {law: Counter() for law in LAWS} for age in AGES}
    settlements, ties = ({str(age): Counter() for age in AGES} for _ in range(2))
    rows = [
        _replay_one(paths.pop(row["jetton"]), row, auditors, proofs, settlements, ties)
        for row in canonical
    ]
    require(
        not paths
        and len(rows) == len(canonical)
        and all(
            (a["t0"], a["jetton"]) < (b["t0"], b["jetton"]) for a, b in pairwise(rows)
        ),
        "Missing or out-of-order outcome rows",
    )
    amount.check_publication(root, pins)
    return rows, {
        "n": len(rows),
        "pins": pins,
        "native_checked": len(rows) if "native_audit" in pins else 0,
        "early_source_30_60_sha256": fingerprint,
        "independent_exact_30_matches": len(rows),
        "ordinary_and_conditional": _summary(rows),
        "short_path_audit": proofs,
        "settlement": settlements,
        "same_second_ties": ties,
    }


def compute(window, *, released=None):
    """Read one authorized closed archive and return sorted +15/+30 ordinary/conditional pairs.

    The four fixed archives require no callback. A registered supplemental
    window uses the unchanged lab_early_source release receipt. This function
    performs outcome replay only and never establishes live prefix delivery.
    """
    check_scope(window)
    return replay(window, design(), released)[0]


def _decode_row(entry):
    require(
        type(entry) is dict
        and entry.keys() == {"jetton", "t0", "15", "30"}
        and type(entry["jetton"]) is str
        and re.fullmatch(r"0:[0-9A-F]{64}", entry["jetton"])
        and type(entry["t0"]) is int
        and entry["t0"] > 0,
        "Malformed outcome archive identity",
    )
    result = {name: entry[name] for name in ("jetton", "t0")}
    for age in map(str, AGES):
        packed = entry[age]
        require(
            type(packed) is list and len(packed) == len(LAWS),
            "Incomplete ordinary/conditional pair",
        )
        result[age] = PAIR(*(early.clock.viewed(trial) for trial in packed))
    return result


def _load(expected, spec):
    require(
        type(expected) is str and early.pin(expected),
        "Use the external +15 study seal SHA-256",
    )
    proof = read(BASE / "seal.json", expected)
    report = read(BASE / "report.json", proof["report"])
    raw = unzip(BASE / ROWS, RAW_LIMIT)
    require(
        proof["schema"] == report["schema"] == SCHEMA
        and proof["code"] == digest(__file__)
        and proof["plan"] == report["plan"] == PLAN
        and proof["execution_allowed"] is report["execution_allowed"] is False
        and proof["historical_test_only"] is report["historical_test_only"] is True
        and report["n"]
        == proof["n"]
        == sum(x["launches"] for x in spec["archived_controls"])
        and digest(BASE / ROWS) == proof["archive"]
        and sha256(raw).hexdigest() == proof["rows"] == report["rows"],
        "Changed pinned +15 archived replay",
    )
    result = {window: [] for window in WINDOWS}
    seen = set()
    for line in raw.splitlines():
        item = decode(line)
        require(
            type(item) is dict
            and item.keys() == {"window", "outcome"}
            and item["window"] in result,
            "Unexpected archive member in Dec28 replay",
        )
        row = _decode_row(item["outcome"])
        require(row["jetton"] not in seen, "Repeated launch in Dec28 outcome replay")
        seen.add(row["jetton"])
        result[item["window"]].append(row)
    for expected_window in spec["archived_controls"]:
        name = expected_window["window"]
        group = result[name]
        require(
            len(group) == expected_window["launches"] == report["windows"][name]["n"]
            and all(
                (a["t0"], a["jetton"]) < (b["t0"], b["jetton"])
                for a, b in pairwise(group)
            ),
            "Wrong archived controller roster",
        )
    return result


def load(window, *, expected):
    """Load one externally pinned Dec28 smoke-test window without reading its source archive."""
    require(
        type(window) is str and window in WINDOWS,
        "Only the fixed Dec28 replay windows are published",
    )
    return _load(expected, design())[window]


def deliver(*, build=False, expected=None):
    spec = design()
    paths = BASE / "report.json", BASE / ROWS, BASE / "seal.json"
    if build:
        require(
            not any(path.exists() for path in paths),
            "Outcome publication already started",
        )
    else:
        require(early.pin(expected), "Use the external +15 study seal SHA-256")
        require(read(paths[2], expected)["plan"] == PLAN, "Wrong +15 outcome seal plan")
    groups, results = {}, {}
    for window in WINDOWS:
        groups[window], results[window] = replay(window, spec, None)
    n = sum(len(rows) for rows in groups.values())
    require(
        n == len({row["jetton"] for group in groups.values() for row in group})
        and sum(result["independent_exact_30_matches"] for result in results.values())
        == n,
        "Overlapping Dec28 intervals or incomplete +30 controls",
    )
    tape = b"".join(
        encode({"window": name, "outcome": row})
        for name, group in groups.items()
        for row in group
    )
    require(len(tape) <= RAW_LIMIT, "Outcome replay exceeds its loader limit")
    report = {
        "schema": SCHEMA,
        "plan": PLAN,
        "n": n,
        "historical_test_only": True,
        "execution_allowed": False,
        "network_requests": 0,
        "clocks": spec["clocks"],
        "rows": sha256(tape).hexdigest(),
        "native_checked": sum(result["native_checked"] for result in results.values()),
        "dec29_or_dec30_windows_read": 0,
        "windows": results,
    }
    raw = encode(report, pretty=True)
    archive = gzip.compress(tape, 5, mtime=0)
    seal = {
        "schema": SCHEMA,
        "plan": PLAN,
        "code": digest(__file__),
        "n": n,
        "report": sha256(raw).hexdigest(),
        "rows": report["rows"],
        "archive": sha256(archive).hexdigest(),
        "historical_test_only": True,
        "execution_allowed": False,
    }
    if build:
        for path, data in zip(
            paths, (raw, archive, encode(seal, pretty=True)), strict=True
        ):
            with path.open("xb") as file:
                file.write(data)
        expected = digest(paths[2])
    require(
        read(paths[2], expected) == seal
        and paths[0].read_bytes() == raw
        and paths[1].read_bytes() == archive
        and _load(expected, spec) == groups,
        "The +15 outcome replay differs from the publication",
    )
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", metavar="SEAL")
    args = cli.parse_args()
    print(deliver(build=args.build, expected=args.verify))
