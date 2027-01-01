"""Certify a stake-specific cash range, using the original reserve-box primitives."""

from __future__ import annotations

import argparse
import gzip
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from heapq import nsmallest
from multiprocessing import get_context
from time import perf_counter, process_time

from . import exit_trigger_engine as engine
from . import lab_size_adaptive as pilot
from . import lab_size_adaptive_full as full
from . import lab_size_refine_budget as previous
from . import payout_grid_engine as payout
from . import response_refine_range_engine as cover
from .core import HOME, TON, digest, encode, read, require
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_size_interval"
PLAN = "ea957cb7400f7cca7fbc4e8204adef1ff556d77c82a8b20fc48ca299eb512b42"
LIMIT = 28_000_000
ENGINE_SOURCES = dict(refine_budget=previous, trigger=engine, range=cover, payout=payout)


def plan():
    spec = read(BASE / "plan.json", PLAN)
    audit = read(previous.BASE / "seal.json", spec["source_refined"])
    require(
        all(spec["source_code"][k] == digest(m.__file__) for k, m in ENGINE_SOURCES.items())
        and spec["execution_allowed"] is audit["execution_allowed"] is False
        and audit["plan"] == previous.PLAN,
        "Changed immutable interval prerequisites",
    )
    return spec["source_full"], audit


def tagged(row, size, purpose):
    return dict(key=row["key"], t0=row["t0"], held_period=row["held_period"], size=size, purpose=purpose)


def select(expected, prior):
    raw = unzip(previous.BASE / "labels.jsonl.gz", LIMIT)
    require(sha256(raw).hexdigest() == prior["labels"], "Changed 32768-state output")
    cohorts = defaultdict(list)
    for line in raw.splitlines():
        q = decode(line)
        if (
            q["mode"] == "adaptive"
            and q["purpose"] == "recovery"
            and q["after"]["open_reasons"] == ["budget"]
        ):
            cohorts[q["size"], "budget"].append(tagged(q, q["size"], "budget"))
    for row in full.read_panel(expected=expected):
        for size in pilot.SIZES:
            status = row["sizes"][str(size)]["adaptive"]["status"]
            if status in ("strict", "bounded"):
                role = status + "_control"
                cohorts[size, role].append(tagged(row, size, role))
    sample = []
    for size in pilot.SIZES:
        for role, count in (("budget", 64), ("strict_control", 6), ("bounded_control", 6)):
            cohort = nsmallest(
                count,
                cohorts[size, role],
                key=lambda r: sha256(f"size-interval-v1:{r['key']}:{size}:{role}".encode()).hexdigest(),
            )
            require(len(cohort) == count, "Did not select the preregistered group size")
            sample.extend(cohort)
    return sorted(sample, key=lambda x: (x["t0"], x["key"], x["size"], x["purpose"]))


def split_box(p, held, q, size):
    """Partition by the exact rounded trigger: V*held >= gross*(U+held)."""
    out = size + pilot.rb.COST + cover.ceil(size, 5)
    gross = cover.ceil(out * (10_000 + p["base_fee_bps"]), 10_000)
    yes = cover.constrain(
        q.ul,
        min(q.uh, q.vh * held // gross - held, cover.root(held, q.kh * held // gross)),
        max(q.vl, cover.ceil(gross * (q.ul + held), held)),
        q.vh,
        q.kl,
        q.kh,
    )
    no = cover.constrain(
        max(q.ul, q.vl * held // gross - held + 1, cover.root(held, q.kl * held // gross) + 1),
        q.uh,
        q.vl,
        min(q.vh, (gross * (q.uh + held) - 1) // held),
        q.kl,
        q.kh,
    )
    require(yes is not None or no is not None, "A complete reserve box lost all branches")
    return yes, no


def terminal(p, held, boxes, size):
    require(
        all(q.kl >= p["alpha"] * p["beta"] and q.uh + held <= p["alpha"] for q in boxes),
        "Terminal return cannot be certified inside the reserve constraints",
    )
    low, high = engine.terminal(p, held, boxes)
    # The existing helper deducts 1 TON and the same fixed expense.
    return low + TON - size, high + TON - size


def mandatory(p, held, state, orders, receipt, end):
    affected = receipt is not None and receipt["age"] < end
    boundary = receipt["lt"] if affected else (orders[-1].lt + 1 if orders else 1)
    start, n, reason = payout.stop_before(p, state, held, orders, boundary)
    if start is None:
        raise engine.exact.Missing(reason)
    return start, orders[n:], affected or n < len(orders)


def choice(path, index, state, held, size, receipt, work):
    stop = bisect_left(path.ages, pilot.TRIGGER)
    if stop > len(path.calls):
        raise engine.exact.Missing("unsupported_before_trigger")
    prior = path.calls[index:stop]
    start, suffix, optional = mandatory(path.p, held, state, prior, receipt, pilot.TRIGGER)
    if not optional:
        value = pilot.oracle.move(path.p, pilot.virtual(path, start), False, held)
        if value is None:
            raise engine.exact.Missing("unsupported_trigger_quote")
        age = pilot.EARLY if 5 * (value[0] - size - pilot.rb.COST) >= size else pilot.LATE
        return stop, {age: None}
    boxes = engine.enclosing(path.p, held, [engine.point(path.p, start)], suffix, work)
    terminal(path.p, held, boxes, size)
    grouped = {pilot.EARLY: [], pilot.LATE: []}
    for q in boxes:
        yes, no = split_box(path.p, held, q, size)
        if yes is not None:
            grouped[pilot.EARLY].append(yes)
        if no is not None:
            grouped[pilot.LATE].append(no)
    return stop, {end: val for end, val in grouped.items() if val}


def exit_at(path, index, state, held, size, start, selected, end, j, receipt, work):
    if j >= len(path.states):
        raise engine.exact.Missing("unsupported_terminal_rank")
    if selected is None:
        prefix, suffix, optional = mandatory(path.p, held, state, path.calls[index:j], receipt, end)
        prior = [engine.point(path.p, prefix)]
        if not optional:
            return terminal(path.p, held, prior, size)
        steps = suffix
    else:
        prior = selected
        steps = path.calls[start:j]
    boxes = engine.enclosing(path.p, held, prior, steps, work)
    return terminal(path.p, held, boxes, size)


def rank_limit(path, end, entries):
    n = len(path.indices(end)) * entries
    if n > pilot.rb.MAX_PAIRS or n * max(1, len(path.ages)) > pilot.rb.MAX_STEPS:
        raise engine.exact.Missing("rank_budget")
    return n


def result(path, claims, size):
    allowed, _, _, _, prices = pilot.entry_model.context(path.signal, size, ((105, 100),))
    limit, visible, blocked = prices[0]
    require(allowed, "A selected certificate must have a minute quote")
    entries = path.indices(pilot.ENTRY)
    early_tie = any(c["age"] == pilot.EARLY for c in claims)
    receipt = next((c for c in claims if c["age"] > pilot.ENTRY), None)
    work = engine.grid.Work(Counter())
    bounds = []
    misses, terminal_ranks = 0, 0
    opened, sides = set(), set()
    for i in entries:
        admission, independent = pilot.entry(path, i, size, limit)
        if admission == "miss":
            bounds.append((0, 0))
            misses += 1
            continue
        if admission == "open_entry":
            opened.add(admission)
            continue
        quantity, state = engine.transact(path.p, path.states[i], True, size)
        require(
            quantity == independent[0]
            and pilot.virtual(path, state) == independent[1]
            and quantity >= limit
            and not blocked,
            "The same exact entry changed",
        )
        try:
            start, routes = choice(path, i, state, quantity, size, receipt, work)
        except engine.exact.Missing as issue:
            opened.add(str(issue))
            continue
        for end, selected in routes.items():
            sides.add(end)
            try:
                rank_limit(path, end, len(entries))
                if end == pilot.EARLY and early_tie:
                    raise engine.exact.Missing("claim_at_exit")
                for j in path.indices(end):
                    try:
                        bounds.append(
                            exit_at(
                                path, i, state, quantity, size, start, selected, end, j, receipt, work
                            )
                        )
                        terminal_ranks += 1
                    except engine.exact.Missing as issue:
                        opened.add(str(issue))
            except engine.exact.Missing as issue:
                opened.add(str(issue))
    if opened:
        low = high = None
        status = "open"
    else:
        require(bounds, "Complete certificate found no amounts")
        low, high = min(a for a, _ in bounds), max(b for _, b in bounds)
        status = "miss" if misses == len(entries) else "finite_bound"
        require(-size - pilot.rb.COST <= low <= high, "Invalid supported certificate")
    out = dict(
        status=status,
        low=low,
        high=high,
        lower20=None if low is None else 5 * low >= size,
        upper20=None if high is None else 5 * high >= size,
        severe_low=None if high is None else 5 * high <= -size,
        severe_high=None if low is None else 5 * low <= -size,
        visible=visible,
        blocked=blocked,
        min_out=limit,
        entries=len(entries),
        misses=misses,
        certified_terminal_ranks=terminal_ranks,
        selected_exits=sorted(sides),
        open_reasons=sorted(opened),
        boxes_nodes=work.boxes.used,
        peak_boxes=work.boxes.peak,
    )
    work.close()
    return out


def compare(raw, anchor, *, independent):
    if raw["low"] is None or anchor["low"] is None:
        return "open", None
    lo, hi = max(raw["low"], anchor["low"]), min(raw["high"], anchor["high"])
    if lo > hi:
        return "disputed", None
    overlap = lo, hi
    if (raw["low"], raw["high"]) == (anchor["low"], anchor["high"]):
        return "equal", overlap
    if independent:
        return ("encloses_exact" if overlap == (anchor["low"], anchor["high"]) else "disputed"), overlap
    return ("contained" if overlap == (raw["low"], raw["high"]) else "wider_or_partial"), overlap


def compute(job):
    subset, (path, claims) = job
    begin = process_time()
    rows = []
    for probe in subset:
        require(probe["t0"] == path.signal["t0"], "Unpaired route time")
        rows.append(dict(probe, certificate=result(path, claims, probe["size"])))
    return rows, process_time() - begin, previous.rss_mib()


def verify_controls(rows, expected):
    keys = {r["key"] for r in rows}
    original = {r["key"]: r for r in full.read_panel(expected=expected) if r["key"] in keys}
    require(original.keys() == keys, "Missing exact control and original minute data")
    for probe in rows:
        anchor = original[probe["key"]]["sizes"][str(probe["size"])]["adaptive"]
        allowed = original[probe["key"]]["sizes"][str(probe["size"])]
        raw = probe["certificate"]
        require(
            (raw["min_out"], raw["visible"], raw["blocked"])
            == (allowed["min_out"], allowed["visible"], allowed["blocked"])
            and raw["entries"] == anchor["entries"]
            and raw["misses"] == anchor["misses"],
            "Original price, entry ranks, or refusals changed",
        )
        if probe["purpose"] != "budget":
            probe["exact_check"], _ = compare(raw, anchor, independent=True)
            require(probe["exact_check"] != "disputed", "The certificate lost verified exact support")
        if probe["size"] == TON:
            official = original[probe["key"]]["r1_anchor"]
            status, inter = compare(raw, official, independent=False)
            probe["official_check"] = status
            probe["official_certificate_intersection"] = inter
            if status == "disputed":
                probe["certificate"] = raw | dict(
                    status="disputed",
                    low=None,
                    high=None,
                    lower20=None,
                    upper20=None,
                    severe_low=None,
                    severe_high=None,
                    open_reasons=raw["open_reasons"] + ["official_disjoint"],
                )


def report(rows):
    def summary(cells):
        closed = [r for r in cells if r["certificate"]["low"] is not None]
        widths = sorted(r["certificate"]["high"] - r["certificate"]["low"] for r in closed)
        return dict(
            count=len(cells),
            types=dict(Counter(r["certificate"]["status"] for r in cells)),
            official=dict(Counter(r["official_check"] for r in cells if "official_check" in r)),
            exact_controls=dict(Counter(r["exact_check"] for r in cells if "exact_check" in r)),
            finite_count=len(closed),
            lower20=sum(r["certificate"]["lower20"] for r in closed),
            possible20=sum(r["certificate"]["upper20"] for r in closed),
            severe=sum(r["certificate"]["severe_low"] for r in closed),
            median_width_nt=widths[len(widths) // 2] if widths else None,
            causes=dict(Counter(e for r in cells for e in r["certificate"]["open_reasons"])),
        )

    return dict(
        plan=PLAN,
        execution_allowed=False,
        scope={
            role: {
                str(z): summary([r for r in rows if r["size"] == z and r["purpose"] == role])
                for z in pilot.SIZES
            }
            for role in ("budget", "strict_control", "bounded_control")
        },
    )


def run(*, build=False):
    expected, prior = plan()
    selection = select(expected, prior)
    sealed_selection = b"".join(encode(r) for r in selection)
    pick = BASE / "roster.jsonl.gz"
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
        if not pick.exists():
            with pick.open("xb") as file:
                file.write(gzip.compress(sealed_selection, 5, mtime=0))
    require(unzip(pick, LIMIT) == sealed_selection, "Changed preregistered subset")
    groups = defaultdict(list)
    for r in selection:
        groups[r["key"]].append(r)
    started = perf_counter()
    paths = previous.read_underlying(set(groups))
    collected = []
    used = rss = 0.0
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as workers:
        tasks = ((sample, paths[key]) for key, sample in groups.items())
        for rows, duration, memory in workers.map(compute, tasks, chunksize=4):
            collected.extend(rows)
            used += duration
            rss = max(rss, memory)
    elapsed = perf_counter() - started
    require(
        [{k: r[k] for k in probe} for probe, r in zip(selection, collected, strict=True)] == selection,
        "Output order differs from frozen subset",
    )
    verify_controls(collected, expected)
    doc = report(collected)
    raw = b"".join(encode(r) for r in collected)
    parsed = encode(doc, pretty=True)
    seal = dict(
        plan=PLAN,
        execution_allowed=False,
        roster=sha256(sealed_selection).hexdigest(),
        labels=sha256(raw).hexdigest(),
        report=sha256(parsed).hexdigest(),
    )
    if build:
        for name, body in (
            ("labels.jsonl.gz", gzip.compress(raw, 5, mtime=0)),
            ("report.json", parsed),
            ("seal.json", encode(seal, pretty=True)),
        ):
            with (BASE / name).open("xb") as file:
                file.write(body)
    require(
        read(BASE / "seal.json") == seal
        and (BASE / "report.json").read_bytes() == parsed
        and unzip(BASE / "labels.jsonl.gz", LIMIT) == raw,
        "Conservative interval results changed",
    )
    print(f"Four processes; {elapsed:.2f}s wall, {used:.2f}s worker CPU; peak worker RSS {rss:.1f} MiB")
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    opts = cli.parse_args()
    print(encode(run(build=opts.build), pretty=True).decode())
