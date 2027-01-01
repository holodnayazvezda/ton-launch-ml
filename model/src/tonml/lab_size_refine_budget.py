"""Revisit only budget-limited archive outcomes with a larger exact search."""

from __future__ import annotations

import argparse
import gzip
import resource
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from heapq import nsmallest
from multiprocessing import get_context
from time import perf_counter, process_time

from . import lab_size_adaptive as pilot
from . import lab_size_adaptive_full as full
from .core import HOME, TON, digest, encode, read, require
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_size_refine_budget"
PLAN = "f586ad475365a3fb84d0e859707268c925d3abc81ba10d388e2b3855dcba4539"
EXTENDED = 32768
BEFORE = 8192
LIMIT = 28_000_000
CONTROLS = 32
EXITS = dict(zip(pilot.MODES, (None, pilot.EARLY, pilot.LATE), strict=True))


def plan():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["baseline"] == pilot.r1.SEAL
        and spec["pilot_code"] == digest(pilot.__file__)
        and spec["full_reader_code"] == digest(full.__file__)
        and spec["states"] == {"original": BEFORE, "extended": EXTENDED}
        and pilot.BUDGET == BEFORE
        and EXTENDED == 4 * BEFORE
        and spec["execution_allowed"] is False,
        "Changed route implementation, archive or registered limit",
    )
    return spec["full_panel_seal"]


def chosen(expected):
    probes = []
    finite = defaultdict(list)
    for row in full.read_panel(expected=expected):
        fixed = {k: row[k] for k in ("key", "t0", "held_period")}
        for size in pilot.SIZES:
            for mode in EXITS:
                loc = row["sizes"][str(size)][mode]
                if loc["status"] == "unknown" and loc["open_reasons"] == ["budget"]:
                    probes.append(dict(fixed, size=size, mode=mode, purpose="recovery"))
                elif loc["status"] in ("strict", "bounded"):
                    finite[(size, mode)].append(fixed)
    require(
        len(probes) == 6891 and len({r["key"] for r in probes}) == 789,
        "Different original budget-only population",
    )
    for (size, mode), candidates in finite.items():
        subset = nsmallest(
            CONTROLS,
            candidates,
            key=lambda r: sha256(f"size-refine-budget-v1:{r['key']}:{size}:{mode}".encode()).hexdigest(),
        )
        require(len(subset) == CONTROLS, "Incomplete known-outcome controls")
        probes.extend(dict(r, size=size, mode=mode, purpose="finite_control") for r in subset)
    return sorted(probes, key=lambda x: (x["t0"], x["key"], x["size"], x["mode"]))


def read_underlying(keys):
    evidence = pilot.payout_grid.chosen()
    tape = pilot.rb.unpack(pilot.rb.TAPE, pilot.rb.TAPE_SHA)
    have = {}
    for i, (state, line) in enumerate(zip(pilot.curve.rows(), tape.splitlines(), strict=True)):
        key = sha256(state["jetton"].upper().encode()).hexdigest()
        if key not in keys:
            continue
        original = pilot.FreshPath(decode(line), state)
        payout = evidence.get(i)
        if payout is None:
            have[key] = (original, [])
        else:
            clean = pilot.FreshPath((state["jetton"], payout["records"], [], None), state)
            have[key] = (clean, pilot.portable.evidence(original, clean, payout))
    require(have.keys() == keys, "Missing authenticated path")
    return have


def more_work(path, size, expiry, entries, limit, claims):
    """Same outer bookkeeping as the pilot, with a larger route work limit alone."""
    post_entry = next((claim for claim in claims if claim["age"] > pilot.ENTRY), None)
    tied = any(claim["age"] == pilot.EARLY for claim in claims)
    cash, sides, reasons = [], set(), set()
    misses = conditional = nodes = 0
    for i, (state, accepted) in entries.items():
        if state == "miss":
            cash.append(0)
            misses += 1
            continue
        if state == "open_entry":
            reasons.add(state)
            continue
        units, reserve = accepted
        marks, actions, opened, exposed, count = pilot.routes(
            path, i, units, reserve, size, expiry, post_entry, tied, EXTENDED - nodes
        )
        cash.extend(marks)
        sides.update(actions)
        reasons.update(opened)
        conditional += exposed
        nodes += count
    if misses == len(entries):
        status = "miss"
    elif reasons:
        status = "unknown"
    elif len(entries) == len(cash) == 1 and not conditional:
        status = "strict"
    else:
        require(cash, "An accepted finite trial had no terminal cash")
        status = "bounded"
    low, high = (None, None) if reasons else (min(cash), max(cash))
    if low is not None:
        require(-size - pilot.rb.COST <= low <= high, "Invalid supported cash interval")
    return dict(
        status=status,
        low=low,
        high=high,
        entries=len(entries),
        misses=misses,
        min_out=limit,
        selected_exits=sorted(sides),
        open_reasons=sorted(reasons),
        nodes=nodes,
        lower20=None if low is None else 5 * low >= size,
        upper20=None if high is None else 5 * high >= size,
    )


def rss_mib():
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum / (1024**2 if sys.platform == "darwin" else 1024)


def compare_work(job):
    probes, (path, claims), known = job
    started = process_time()
    by_amount = {}
    trials = []
    for probe, before in zip(probes, known, strict=True):
        size, mode = probe["size"], probe["mode"]
        require(probe["t0"] == path.signal["t0"], "Unpaired route time")
        if size not in by_amount:
            offered, _, _, _, prices = pilot.entry_model.context(path.signal, size, ((105, 100),))
            needed, visible, blocked = prices[0]
            require(offered, "A chosen computation did not have a pre-decision quote")
            entries = {i: pilot.entry(path, i, size, needed) for i in path.indices(pilot.ENTRY)}
            by_amount[size] = (entries, needed, visible, blocked)
        entries, limit, visible, blocked = by_amount[size]
        expiry = EXITS[mode]
        original = pilot.measure(path, size, expiry, entries, limit, claims)
        require(
            all(before[k] == v for k, v in original.items())
            and before["visible"] == visible
            and before["blocked"] == blocked,
            "The original exact search does not reproduce at its registered cap",
        )
        result = full.add_endpoints(more_work(path, size, expiry, entries, limit, claims), size)
        require(
            result["entries"] == original["entries"]
            and result["misses"] == original["misses"]
            and result["nodes"] >= original["nodes"],
            "A compute-limit change altered entry or reduced explored states",
        )
        if probe["purpose"] == "finite_control":
            require(
                result["low"] is not None
                and original["low"] <= result["low"] <= result["high"] <= original["high"],
                "Extended enumeration escaped an already complete interval",
            )
        trials.append(
            dict(
                **probe,
                before=full.add_endpoints(original, size),
                after=result | dict(visible=visible, blocked=blocked),
            )
        )
    return trials, process_time() - started, rss_mib()


def compute(probes, expected, workers):
    picked = defaultdict(list)
    for r in probes:
        picked[r["key"]].append(r)
    keys = set(picked)
    first = perf_counter()
    history = read_underlying(keys)
    ref = {
        r["key"]: [r["sizes"][str(task["size"])][task["mode"]] for task in picked[r["key"]]]
        for r in full.read_panel(expected=expected)
        if r["key"] in keys
    }
    require(ref.keys() == keys, "Missing budget-control rows")
    on_cpu = perf_counter()
    jobs = ((r, history[key], ref[key]) for key, r in picked.items())
    reports = []
    total_cpu = max_rss = 0.0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as workers_pool:
        for i, (results, duration, rss) in enumerate(
            workers_pool.map(compare_work, jobs, chunksize=4), 1
        ):
            reports.extend(results)
            total_cpu += duration
            max_rss = max(max_rss, rss)
            if i % 100 == 0:
                print(f"{i}/{len(picked)} selected historical launches completed", flush=True)
    finish = perf_counter()
    print(
        f"Inputs {on_cpu - first:.2f}s; {workers} processes {finish - on_cpu:.2f}s; "
        f"worker CPU {total_cpu:.2f}s; peak worker RSS {max_rss:.1f} MiB; coordinator RSS {rss_mib():.1f} MiB",
        flush=True,
    )
    require(
        [{k: r[k] for k in probe} for probe, r in zip(probes, reports, strict=True)] == probes,
        "Output no longer matches the preregistered order",
    )
    return reports


def audit_payout(rows):
    """Only invoked after the increase has been calculated for every cell."""
    keys = {r["key"] for r in rows if r["size"] == TON}
    sealed = {r.key: r for r in pilot.trigger.rows() if r.key in keys}
    require(sealed.keys() == keys, "Missing published 1 TON controls")
    for r in rows:
        if r["size"] != TON:
            continue
        old = sealed[r["key"]]
        require(old.t0 == r["t0"], "Published control date changed")
        anchor = dict(zip(pilot.MODES, (old.outcome, old.early, old.late), strict=True))[r["mode"]]
        r["published"] = dict(
            status=anchor.status,
            low=anchor.low,
            high=anchor.high,
            lower20=None if anchor.low is None else 5 * anchor.low >= TON,
        )
        check = Counter()
        try:
            pilot.compare(r["after"], anchor, TON, r["mode"], check, r["key"])
        except ValueError as fault:
            r["published_check"] = "disputed"
            r["comparison_error"] = str(fault)
            r["after"] = r["after"] | dict(
                status="disputed",
                low=None,
                high=None,
                lower20=None,
                upper20=None,
                severe_low=None,
                severe_high=None,
                open_reasons=sorted(set(r["after"]["open_reasons"]) | {"anchor_disagreement"}),
            )
        else:
            require(len(check) == 1, "Missing comparison class")
            r["published_check"] = next(iter(check)).rsplit("/", 1)[-1]


def group_shapes(rows):
    completed = [r for r in rows if r["after"]["low"] is not None]
    return dict(
        cells=len(rows),
        before_status=dict(Counter(r["before"]["status"] for r in rows)),
        after_status=dict(Counter(r["after"]["status"] for r in rows)),
        finite_after=len(completed),
        new_lower20=sum(
            r["after"]["lower20"] is True and r["before"]["lower20"] is not True for r in completed
        ),
        new_upper20=sum(
            r["after"]["upper20"] is True and r["before"]["upper20"] is not True for r in completed
        ),
        new_severe_lower=sum(
            r["after"]["severe_low"] is True and r["before"]["severe_low"] is not True for r in completed
        ),
        open_reasons=dict(Counter(e for r in rows for e in r["after"]["open_reasons"])),
        finite_preserved=sum(
            r["before"]["low"] is not None
            and (r["before"]["low"], r["before"]["high"]) == (r["after"]["low"], r["after"]["high"])
            for r in rows
        ),
        official_before_positive=sum(r.get("published", {}).get("lower20") is True for r in rows),
        official_positive_recovered=sum(
            r.get("published", {}).get("lower20") is True and r["after"]["lower20"] is True for r in rows
        ),
        official_cash_comparison=dict(
            Counter(r["published_check"] for r in rows if "published_check" in r)
        ),
    )


def report(rows):
    arms = defaultdict(list)
    for r in rows:
        scope = ("all", "held") if r["held_period"] is not None else ("all",)
        for k in scope:
            arms[(k, r["purpose"], r["size"], r["mode"])].append(r)
    return dict(
        plan=PLAN,
        execution_allowed=False,
        original_ceiling=BEFORE,
        extended_ceiling=EXTENDED,
        scopes={
            period: {
                kind: {
                    str(size): {mode: group_shapes(arms[(period, kind, size, mode)]) for mode in EXITS}
                    for size in pilot.SIZES
                }
                for kind in ("recovery", "finite_control")
            }
            for period in ("all", "held")
        },
    )


def deliver(*, build=False, workers=6):
    expected = plan()
    roster = chosen(expected)
    frozen = b"".join(encode(r) for r in roster)
    path = BASE / "roster.jsonl.gz"
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
        if not path.exists():
            with path.open("xb") as file:
                file.write(gzip.compress(frozen, 5, mtime=0))
    require(unzip(path, LIMIT) == frozen, "Budget-only selection changed")
    rows = compute(roster, expected, workers)
    audit_payout(rows)
    result = report(rows)
    packed = b"".join(encode(r) for r in rows)
    summary = encode(result, pretty=True)
    seal = dict(
        plan=PLAN,
        execution_allowed=False,
        roster=sha256(frozen).hexdigest(),
        labels=sha256(packed).hexdigest(),
        report=sha256(summary).hexdigest(),
    )
    if build:
        for name, body in (
            ("labels.jsonl.gz", gzip.compress(packed, 5, mtime=0)),
            ("report.json", summary),
            ("seal.json", encode(seal, pretty=True)),
        ):
            with (BASE / name).open("xb") as file:
                file.write(body)
    require(
        read(BASE / "seal.json") == seal
        and (BASE / "report.json").read_bytes() == summary
        and unzip(BASE / "labels.jsonl.gz", LIMIT) == packed,
        "Refined-budget artifacts did not reproduce",
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    require(args.workers > 0, "Expected at least one worker")
    result = deliver(build=args.build, workers=args.workers)
    for area in ("all", "held"):
        print(area)
        for size, by_mode in result["scopes"][area]["recovery"].items():
            item = by_mode["adaptive"]
            print(size, item["finite_after"], item["cells"], item["new_lower20"], item["open_reasons"])
