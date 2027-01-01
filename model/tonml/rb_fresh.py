"""Reproduce the 1 TON conditional response labels on a single complete local ton_day window."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from hashlib import sha256

from . import response_bounds as rb
from .core import HOME, digest, read, require, utc

BASE = HOME / "rb_fresh"
PLAN = "acc258df269ff6d18e0d2cd0964d67f7c3b4cadf426e4a42c392e78fb3c5c377"
SEAL = "de9782d7b129b85052e1570cbabb8f69812aef0a786f2d7bce5a6fa7ced00cbc"
WINDOWS = (
    "20261228T000000Z_20261228T060000Z",
    "20261228T060000Z_20261228T120000Z",
    "20261228T120000Z_20261228T180000Z",
)
FIELDS = (*rb.FIELDS, "strict180", "strict_reason")
STAMP = "%Y%m%dT%H%M%SZ"


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["base"] == rb.SEAL and not spec["execution_allowed"] and tuple(spec["windows"]) == WINDOWS,
        "Unknown fresh integration study",
    )
    rb.manifest()
    return spec


def parse(window):
    require(
        type(window) is str and re.fullmatch(r"[0-9]{8}T[0-9]{6}Z_[0-9]{8}T[0-9]{6}Z", window),
        "Expected an exact ton_day window ID in UTC",
    )
    parts = window.split("_")
    start, end = [
        int(datetime.strptime(stamp, STAMP).replace(tzinfo=timezone.utc).timestamp()) for stamp in parts
    ]
    require(utc("2026-12-28") <= start < end <= start + 86400, "Invalid ton_day time span")
    return start, end


def compute(window, *, native=False):
    """No client. Requires complete sealed local outcomes. Native explicitly requires additional proof."""
    parse(window)
    require(type(native) is bool, "Native must be a boolean")
    pins = design()["windows"].get(window, {})
    if pins and native:
        require("native_audit" in pins, "No native receipt registered for this integration window")
    from . import rb_fresh_source as src

    try:
        root, header, launches, records = src.load_window(window, pins)
        it = (
            src.native(root, header, launches, records, pins)
            if native
            else src.indexed(root, header, launches, records)
        )
        rows = sorted(it, key=lambda r: (r["t0"], r["jetton"]))
        require(
            len(rows) == len({r["jetton"] for r in rows}) == header["count"]
            and all(
                set(r) == set(FIELDS)
                and r["split"] == window
                and r["source"] == "ton_day"
                and (
                    (type(r["strict180"]) is int and r["strict_reason"] is None)
                    or (
                        r["strict180"] is None and type(r["strict_reason"]) is str and r["strict_reason"]
                    )
                )
                for r in rows
            ),
            "Missing or malformed fresh labels",
        )
        require(
            header["results"] == digest(root / "results.json")
            and header["commitment"] == digest(root / "commitment.json"),
            "Window changed during replay",
        )
    except (OSError, KeyError, StopIteration) as error:
        raise ValueError(f"Incomplete or unrecognized local evidence for {window}") from error
    return rows


def compare(window):
    indexed = compute(window)
    native = compute(window, native=True)
    require(rb.raw_labels(indexed) == rb.raw_labels(native), "Native and index response bounds differ")
    return indexed


def reconstruct():
    from . import rb_fresh_engine as engine

    doc = design()
    windows = {}
    groups = []
    for name, pins in doc["windows"].items():
        has_native = "native_audit" in pins
        rows = compare(name) if has_native else compute(name)
        groups.extend(rows)
        windows[name] = dict(
            **rb.group(rows),
            native_matches=len(rows) if has_native else None,
            labels=sha256(rb.raw_labels(rows)).hexdigest(),
            strict180=sum(r["strict180"] is not None for r in rows),
        )
    require(len({x["jetton"] for x in groups}) == len(groups), "Overlapping integration cohort")
    raw = rb.raw_labels(groups)
    return dict(
        plan=PLAN,
        base=rb.SEAL,
        windows=windows,
        historical_matches=engine.historical(),
        n=len(groups),
        labels=sha256(raw).hexdigest(),
        execution_allowed=False,
    ), raw


def report():
    design()
    require(SEAL, "Unsealed fresh integration")
    card = read(BASE / "seal.json", SEAL)
    require(card["plan"] == PLAN and card["execution_allowed"] is False, "Wrong fresh receipt")
    return read(BASE / "report.json", card["report"])


def verify(*, sources=False):
    """Check only the three named integration archives, never discover other windows."""
    doc = report()
    raw = rb.unpack(BASE / "labels.jsonl.gz", doc["labels"])
    rows = [json.loads(line) for line in raw.splitlines()]
    require(
        len(rows) == len({r["jetton"] for r in rows}) == doc["n"]
        and all(
            set(r) == set(FIELDS) and r["split"] in WINDOWS and r["source"] == "ton_day" for r in rows
        )
        and tuple(doc["windows"]) == WINDOWS
        and doc["historical_matches"] == rb.N,
        "Invalid fresh comparison",
    )
    for name in WINDOWS:
        sample = [r for r in rows if r["split"] == name]
        summary = doc["windows"][name]
        require(
            sha256(rb.raw_labels(sample)).hexdigest() == summary["labels"]
            and summary["native_matches"] == (None if name == WINDOWS[0] else len(sample))
            and all(summary[k] == v for k, v in rb.group(sample).items()),
            "Incorrect integration results",
        )
    if sources:
        require(reconstruct() == (doc, raw), "Fresh local replay changed")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", help="Reconstruct this named, completed local window")
    parser.add_argument("--compare", action="store_true", help="Require exact native BOC parity")
    parser.add_argument(
        "--sources", action="store_true", help="Recheck the three registered windows from local archives"
    )
    opts = parser.parse_args()
    require(not opts.compare or opts.window, "--compare needs a named window")
    require(
        not opts.window or not opts.sources, "Choose one named replay or the registered source audit"
    )
    if opts.window:
        values = compare(opts.window) if opts.compare else compute(opts.window)
        print(rb.raw_labels(values).decode(), end="")
    else:
        results = verify(sources=opts.sources)
        for key, d in results["windows"].items():
            print(
                key,
                "n",
                d["n"],
                "native",
                d["native_matches"],
                "strict180",
                d["strict180"],
                "status",
                d["status"],
            )


if __name__ == "__main__":
    main()
