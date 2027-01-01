"""Rebuild the four-stake early labels on one explicitly released local archive."""

from __future__ import annotations

import argparse
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256

from . import lab_early_source as source
from . import lab_early_sizes as sizes
from . import lab_entry_dec28 as dec28
from .core import END, HOME, ROOT, TON, digest, encode, read, require
from .update import directory
from .verify import lines

BASE = HOME / "lab_amount_source"
PLAN = "bff6341c026d15e7bd9af96d8ce45bbb570d6dbfc22b8ca30a6206db93921795"
ENTRY_RELEASE = "data/ton_ml/lab_entry_dec28/seal.json"
SIZE_RELEASE = "data/ton_ml/lab_early_sizes/seal.json"
CLOCK_RELEASE = "data/ton_ml/lab_early_clock/seal.json"
CANONICAL = str(TON)
clock = source.clock


def design():
    plan = read(BASE / "plan.json", PLAN)
    require(
        plan["execution_allowed"] is False and plan["historical_test_only"] is True
        and all(digest(ROOT / path) == pin for path, pin in plan["sources"].items())
        and plan["test_windows"] == list(source.WINDOWS)
        and plan["clock"] == list(clock.EARLY)
        and plan["maturity_age"] == END
        and plan["sizes_nanoton"] == list(sizes.adaptive.SIZES)
        and plan["cap_bps"] == sizes.adaptive.rb.CAP
        and plan["state_ceiling"] == sizes.adaptive.BUDGET
        and plan["sources"][CLOCK_RELEASE] == source.CLOCK_SEAL,
        "Changed amount source contract",
    )
    sealed_sizes = read(sizes.BASE / "seal.json", plan["sources"][SIZE_RELEASE])
    require(
        sealed_sizes["plan"] == sizes.PLAN and sealed_sizes["code"] == digest(sizes.__file__)
        and sealed_sizes["execution_allowed"] is False
        and sealed_sizes["clock_seal"] == source.CLOCK_SEAL,
        "Amount adapter no longer matches the historical labels",
    )
    return plan


def captured(records, collected):
    for record in records:
        master = record[-1]["launch"]["account"]
        require(master not in collected, "Repeated input path")
        collected[master] = record
        yield record


def check_publication(root, pins):
    from ton_ml_window import safe

    require(
        all(digest(safe(root / (key + ".json"))) == pins[key] for key in source.PINS),
        "Archive changed during amount adjudication",
    )


def verified_window(window, released):
    # The canonical guard must run before obtaining any target archive path.
    pins, ended = source.boundary(window, released, time.time_ns())
    source.clock_release()
    if ended is not None:
        source.validate_boundary(directory(window), window, pins, ended)
    src = source.impact.src
    root, header, launches, events = src.load_window(window, pins)
    original, saved = source.prefixes(root, header)
    refs = source.references(root, header, launches, events, pins)
    minute_anchor = source.trigger.paths(root, header, launches, events, dict(refs))
    paths = {}
    canonical = source.joined(
        captured(source.source_paths(root, header, launches, events, refs, saved), paths),
        minute_anchor,
        original,
    )
    require(
        len(canonical) == len(paths) == header["count"] == len({row["jetton"] for row in canonical})
        and {row["jetton"] for row in canonical} == paths.keys(),
        "Incomplete canonical amount archive",
    )
    check_publication(root, pins)
    return root, pins, canonical, paths


def early_paths(record, canonical):
    original, clean, payout, _, _, reconstructed = record
    minute = source.minute_data.project(reconstructed)
    signal = clock.new_context(original, clean, minute)
    active = clock.shifted(original, signal)
    checks = Counter()
    alternate, proof = clock.settlement(original, clean, payout, active, checks)
    claims = clock.ep.portable.evidence(active, alternate, proof) if proof is not None else ()
    require(
        len(checks) <= 1
        and (alternate is not None) == bool(claims)
        and (alternate is not None or canonical.ordinary == canonical.conditional)
        and len(active.ages) == bisect_right(original.ages, clock.EARLY[-1])
        and active.states == original.states[: len(active.calls) + 1]
        and all(
            (bisect_left(active.ages, stock), bisect_right(active.ages, stock))
            == (bisect_left(original.ages, physical), bisect_right(original.ages, physical))
            for physical, stock in zip(clock.EARLY, clock.ORIGINAL, strict=True)
        ),
        "Different clock, state, source proof or same-second rank",
    )
    return active, alternate, claims, next(iter(checks), "no_verified_source")


def close_budget(exact, path, claims, size, method):
    """Use the historical reserve check for the same path and a sole 8192-state limit."""
    box = None
    if exact["open_reasons"] == ["budget"]:
        require(exact["status"] == "unknown" and exact["nodes"] == sizes.adaptive.BUDGET,
                "Budget-only proof requires the original open exhausted search")
        box = sizes.interval_for(path, claims, size, exact)
        if box["comparison"].startswith("disputed"):
            return sizes.withhold(exact, size, box["comparison"]), box
        if box["comparison"] == "complete_box":
            result = sizes.head(exact | {
                "status": "bounded", "low": box["low"], "high": box["high"],
                "selected_exits": box["selected_exits"], "open_reasons": [], "source": "reserve_interval",
            }, size)
            return result, box
    return exact | {"source": method}, box


def one_size(active, alternate, claims, size, canonical):
    ordinary = sizes.exact_outcome(active, size, ())
    option = sizes.exact_outcome(alternate, size, claims) if alternate is not None else ordinary
    require(
        ordinary["quoteable"] == option["quoteable"]
        and all(ordinary[k] == option[k] for k in sizes.QUOTE_FIELDS[:-1]),
        "The alternative proof changed the decision quote or placement rank count",
    )
    chosen, path, used = option, alternate or active, claims
    method = "conditional_exact" if alternate is not None else "ordinary_exact"
    if ordinary["low"] is not None:
        if option["low"] is not None and (ordinary["low"], ordinary["high"], ordinary["misses"]) != (
            option["low"], option["high"], option["misses"]
        ):
            chosen = sizes.withhold(option, size, "ordinary_conditional_conflict")
            method = "withheld"
        elif option["low"] is None:
            chosen, path, used = ordinary, active, ()
            method = "ordinary_exact"
    primary, box = close_budget(chosen, path, used, size, method)
    comparison, generic_ordinary = None, None
    ordinary_exact = ordinary
    if size == TON:
        ordinary_head, primary = map(sizes.source_outcome, canonical)
        comparison = {
            "ordinary": sizes.canonical_comparison(ordinary, ordinary_head),
            "conditional": sizes.canonical_comparison(option, primary),
        }
        if box is not None and box["comparison"] == "complete_box" and primary["low"] is not None:
            if max(primary["low"], box["low"]) > min(primary["high"], box["high"]):
                box = sizes.disputed_certificate(box, "disputed_canonical_box")
        ordinary_exact, generic_ordinary = ordinary_head, ordinary
        ordinary_box = None
    elif path is active and chosen is ordinary and not used:
        ordinary_head, ordinary_box = primary, box
    else:
        # Conditional fallback was already fixed from the raw ordinary exact
        # result before obtaining this ordinary-only certificate.
        ordinary_head, ordinary_box = close_budget(ordinary, active, (), size, "ordinary_exact")
    return (
        primary | {
            "exact": option,
            "ordinary": ordinary_exact,
            "generic_ordinary": generic_ordinary,
            "certificate": box,
            "anchor_comparison": comparison,
        },
        ordinary_head | {"exact": ordinary, "certificate": ordinary_box},
    )


def quote_parity(state, size, *cells):
    offered, _, _, _, (cap,) = source.entry.context(state, size, ((105, 100),))
    expected = cap if offered else (None, False, None)
    require(
        all(
            cell["quoteable"] == offered
            and (cell["min_out"], cell["visible"], cell["blocked"]) == expected
            for cell in cells
        ),
        "Amount order differs from the sealed +30 decision prefix",
    )


def compute(window, *, released=None):
    """Return canonical-clock conditional and ordinary amount labels from a closed archive.

    ``released`` is the same read-only external publication verifier required by
    ``lab_early_source.compute``. It must attest any supplemental publication
    before already sealed local inputs are consumed. The built-in archive guard
    owns the protected intervals, exact boundaries and maturity checks.
    """
    design()
    root, pins, canon, paths = verified_window(window, released)
    rows = []
    for anchor in canon:
        master, t0, pair = anchor["jetton"], anchor["t0"], anchor["30"]
        record = paths.pop(master)
        prefix = record[-1]
        require(
            prefix["launch"]["account"] == master and prefix["launch"]["activation_utc"] == t0,
            "Different amount source launch identity",
        )
        active, alternate, claims, settlement = early_paths(record, pair)
        state = source.entry.state({
            "launch": prefix["launch"],
            "events": [event for event in prefix["events"] if event["event_utc"] < t0 + clock.EARLY[0]],
        })
        primary, ordinary = {}, {}
        for size in sizes.adaptive.SIZES:
            conditional_cell, ordinary_cell = one_size(active, alternate, claims, size, pair)
            quote_parity(state, size, conditional_cell, ordinary_cell)
            primary[str(size)], ordinary[str(size)] = conditional_cell, ordinary_cell
        rows.append({
            "jetton": master,
            "t0": t0,
            "decision_ts": t0 + clock.EARLY[0],
            "entry_ts": t0 + clock.EARLY[1],
            "available": t0 + END,
            "minute_sha256": sha256(encode(prefix)).hexdigest(),
            "source_inputs_sha256": record[4],
            "settlement": settlement,
            "execution_allowed": False,
            "sizes": primary,
            "ordinary": ordinary,
        })
    require(not paths, "Unconsumed verified amount inputs")
    check_publication(root, pins)
    return rows


def dec28_reference(plan):
    protocol = dec28.design()
    proof = read(dec28.BASE / "seal.json", plan["sources"][ENTRY_RELEASE])
    archive = read(dec28.BASE / "report.json", proof["report"])
    tape = dec28.BASE / "scores.jsonl"
    require(
        proof["code"] == digest(dec28.__file__) and proof["review"] == digest(dec28.review.__file__)
        and proof["version"] == protocol["version"] and proof["plan"] == archive["plan"] == dec28.PLAN
        and tuple(protocol["windows"]) == source.WINDOWS and protocol["early_clock"] == source.CLOCK_SEAL
        and protocol["source_code"] == digest(source.__file__)
        and digest(tape) == proof["scores"] and not (proof["execution_allowed"] or archive["execution_allowed"]),
        "Different Dec28 reference",
    )
    records = lines(tape)
    rows = {r["jetton"]: r for r in records}
    require(len(records) == len(rows) == plan["test_population"] == protocol["n"], "Dec28 population split")
    return rows, archive["window_sizes"]


def verify_anchor(row, reference):
    require(
        row["t0"] == reference["t0"] and row["minute_sha256"] == reference["minute_sha256"],
        "Different verified Dec28 prefix",
    )
    pred = reference["forecasts"]["30"]
    for label, amount in (("conditional", row["sizes"]), ("ordinary", row["ordinary"])):
        ours = amount[CANONICAL]
        expected = reference["observations"]["30"][label]
        require(
            all(ours[k] == expected[k] for k in expected)
            and ours["quoteable"] == (pred["status"] != "unavailable")
            and ours["visible"] == bool(pred["visible_now"])
            and ours["blocked"] == ((pred["status"] == "blocked") if ours["quoteable"] else None),
            "Canonical 1 TON outcome or prior quote differs from Dec28 publication",
        )


def inspect_window(rows):
    coverage = {}
    for amount in map(str, sizes.adaptive.SIZES):
        coverage[amount] = {}
        for law in ("sizes", "ordinary"):
            cells = [r[law][amount] for r in rows]
            coverage[amount]["conditional" if law == "sizes" else law] = {
                "status": dict(Counter(c["status"] for c in cells)),
                "intervals_adopted": sum(c["source"] == "reserve_interval" for c in cells),
                "confirmed_up20": sum(c["lower20"] is True for c in cells),
                "confirmed_severe": sum(c["severe_low"] is True for c in cells),
                "exact_open": sum(c["exact"]["status"] == "unknown" for c in cells),
                "quoteable": sum(c["quoteable"] for c in cells),
            }
    return {
        "n": len(rows),
        "rows_sha256": sha256(b"".join(map(encode, rows))).hexdigest(),
        "settlement": dict(Counter(r["settlement"] for r in rows)),
        "coverage": coverage,
    }


def deliver(build):
    from ton_ml_window import save

    plan = design()
    reference, counts = dec28_reference(plan)
    windows, matched = {}, 0
    for window in plan["test_windows"]:
        rows = compute(window)
        require(len(rows) == counts[window], "Changed Dec28 test window population")
        for r in rows:
            require(r["jetton"] in reference, "New asset outside the sealed test scope")
            verify_anchor(r, reference.pop(r["jetton"]))
            matched += 1
        windows[window] = inspect_window(rows)
        print(window, len(rows), "sealed launch rows", flush=True)
    require(not reference and matched == plan["test_population"], "Incomplete 1 TON parity validation")
    report = {
        "plan": PLAN,
        "execution_allowed": False,
        "historical_test_only": True,
        "closed_public_archive_count": len(windows),
        "matched_1_ton_both_laws": matched,
        "sealed_gate_checks": matched * len(sizes.adaptive.SIZES) * 2,
        "windows": windows,
    }
    raw = encode(report, pretty=True)
    seal = {
        "plan": PLAN,
        "report": sha256(raw).hexdigest(),
        "code": digest(__file__),
        "execution_allowed": False,
        "entry_reference": plan["sources"][ENTRY_RELEASE],
        "historical_size_reference": plan["sources"][SIZE_RELEASE],
    }
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
        save(BASE / "report.json", raw)
        save(BASE / "seal.json", encode(seal, pretty=True))
    require(read(BASE / "seal.json") == seal and (BASE / "report.json").read_bytes() == raw,
            "Different Dec28 amount source replay")
    print("seal", digest(BASE / "seal.json"), flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("build", "verify"):
        mode.add_argument("--" + action, action="store_true")
    args = cli.parse_args()
    deliver(args.build)
