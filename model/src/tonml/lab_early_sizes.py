"""Frozen four-stake Uranus adaptive execution panel at +30/+35/+90/+95/+215."""

from __future__ import annotations

import argparse
import gzip
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from . import lab_early_clock as clocks
from . import lab_size_adaptive as adaptive
from . import lab_size_interval as interval
from .core import END, HOME, TON, digest, encode, iso, read, require, utc
from .price_assess import unzip

BASE = HOME / "lab_early_sizes"
PLAN = "b69147e3a0f5de1155b9ce89ac27f7d0be161f24a1b7d9e99129787287f478b5"
ANCHOR = "data/ton_ml/lab_early_clock/seal.json"
PROTECTED = utc("2026-12-28")
PHYSICAL_EXITS = {adaptive.EARLY: clocks.EARLY[3], adaptive.LATE: clocks.EARLY[4]}
QUOTE_FIELDS = ("min_out", "visible", "blocked", "entries", "misses")
OPEN = ("unavailable", "unknown", "disputed")
RAW_LIMIT = 180_000_000
portable = clocks.ep.portable


def design():
    plan = read(BASE / "plan.json", PLAN)
    clocks.design()
    adaptive.plan()
    interval.plan()
    require(
        plan["execution_allowed"] is False
        and all(digest(src) == pin for src, pin in plan["sources"].items())
        and plan["population"] == clocks.N
        and (plan["clock"], plan["solver_clock"]) == (list(clocks.EARLY), list(clocks.ORIGINAL))
        and plan["latest_maturity_exclusive"] == iso(PROTECTED)
        and plan["maturity_age"] == END
        and plan["sizes_nanoton"] == list(adaptive.SIZES)
        and plan["cap_bps"] == adaptive.rb.CAP == 500
        and plan["round_trip_nanoton"] == adaptive.rb.COST
        and plan["state_budget"] == adaptive.BUDGET,
        "Changed early-size protocol",
    )
    return plan


def pilot_keys(rows, spec):
    """Membership uses identity, period and evidence coverage, with no payout values."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["period"]].append(row)

    def salted(row):
        return sha256((spec["salt"] + row["key"]).encode()).hexdigest()

    require(all(len(group) >= spec["per_period"] for group in groups.values()), "Empty pilot stratum")
    keys = {
        row["key"]
        for group in groups.values()
        for row in sorted(group, key=salted)[: spec["per_period"]]
    }
    proof_controls = sorted((x for x in rows if x["payments_used"] and x["key"] not in keys), key=salted)
    require(len(proof_controls) >= spec["proof_rows"], "No native proof control coverage")
    keys.update(x["key"] for x in proof_controls[: spec["proof_rows"]])
    require(len(keys) == len(groups) * spec["per_period"] + spec["proof_rows"], "Changed pilot size")
    return keys


def head(card, size):
    status, lo, hi = (card[k] for k in ("status", "low", "high"))
    require(
        status in (*OPEN, "miss", "strict", "bounded")
        and (status in OPEN) == (lo is None) == (hi is None)
        and (lo is None or type(lo) is type(hi) is int and -size - adaptive.rb.COST <= lo <= hi)
        and (status != "miss" or lo == hi == 0)
        and (status != "strict" or lo == hi)
        and card["quoteable"] == (status != "unavailable")
        and type(card["entries"]) is type(card["misses"]) is int
        and card["entries"] > 0 and 0 <= card["misses"] <= card["entries"]
        and (status != "miss" or card["misses"] == card["entries"])
        and (lo is None or card["misses"] == 0 or lo <= 0 <= hi)
        and (status in OPEN or card["misses"] < card["entries"] or status == "miss")
        and (not (card["blocked"] and card["visible"]))
        and (not card["blocked"] or status in (*OPEN, "miss"))
        and (card["quoteable"] == (type(card["min_out"]) is int and card["min_out"] > 0)),
        "Inconsistent admission, status or payoff endpoints",
    )
    return card | {
        "lower20": None if lo is None else 5 * lo >= size,
        "upper20": None if hi is None else 5 * hi >= size,
        "severe_low": None if hi is None else 5 * hi <= -size,
        "severe_high": None if lo is None else 5 * lo <= -size,
    }


def source_outcome(trial):
    q, early = trial.outcome, trial.early
    trigger = {
        "early": [clocks.EARLY[3]], "wait": [clocks.EARLY[4]],
        "both": list(clocks.EARLY[3:]), "possible_both": list(clocks.EARLY[3:]),
        "unavailable": [], "miss": [], "unknown": [],
    }
    return head({
        "quoteable": q.allowed,
        "blocked": early.blocked,
        "visible": early.visible,
        "min_out": early.min_out,
        "low": q.low,
        "high": q.high,
        "status": q.status,
        "entries": q.entries,
        "misses": q.misses,
        "selected_exits": trigger[q.trigger],
        "trigger": q.trigger,
        "prefix": q.prefix,
        "support": q.support,
        "source": "canonical_early_clock",
    }, TON)


def admission(path, size):
    minute = adaptive.entry_model.minute(path.signal)
    allowed, _, _, _, prices = adaptive.entry_model.context(minute, size, ((105, 100),))
    minimum, visible, blocked = prices[0]
    ranks = path.indices(adaptive.ENTRY)
    if allowed:
        entries = {i: adaptive.entry(path, i, size, minimum) for i in ranks}
        require(minimum > 0 and not (blocked and visible), "Invalid price at +30")
        require(not blocked or all(state != "accept" for state, _ in entries.values()), "Physically blocked fill")
    else:
        entries = {}
    if size == TON:
        require(allowed == path.eligible and (not allowed or (minimum, visible) == (path.limit, path.visible)),
                "Changed exact +30 decision wire")
    return {
        "quoteable": allowed,
        "min_out": minimum if allowed else None,
        "visible": visible if allowed else False,
        "blocked": blocked if allowed else None,
        "entries": len(ranks),
    }, entries


def exact_outcome(path, size, claims, expiry=None):
    quote, entries = admission(path, size)
    if not quote["quoteable"]:
        return head(dict(quote, low=None, high=None, status="unavailable", misses=0,
                         selected_exits=[], open_reasons=[], nodes=0, source="generic_exact"), size)
    values = adaptive.measure(path, size, expiry, entries, quote["min_out"], claims)
    require(values["entries"] == quote["entries"], "Changed entry rank count")
    return head(values | quote | dict(
        selected_exits=[PHYSICAL_EXITS[t] for t in values["selected_exits"]], source="generic_exact"
    ), size)


def native_paths(task, expected, controls):
    minute, signal, raw_tape, row, old, paid, period, creator = task
    key, t0, master = old.key, minute["t0"], signal["jetton"]
    require(
        key == expected["key"] == paid.key == sha256(master.upper().encode()).hexdigest()
        and master == minute["jetton"] and signal["parameters"] == minute["parameters"]
        and t0 == expected["t0"] == old.t0 == paid.t0 == signal["t0"]
        and (period, creator) == (expected["period"], expected["creator"])
        and clocks.rb.allowed(t0) and t0 + END < PROTECTED
        and clocks.before(minute["events"], 60)
        == (signal["s60"], signal["r60"], bool(signal["graduated_60s"])),
        "Different launch, held fold, or unsealed source clock",
    )
    path = clocks.af.FreshPath(json.loads(raw_tape), signal)
    clean = clocks.af.FreshPath((master, row["records"], [], None), signal) if row is not None else None
    if controls:
        reference = portable.one(path, clean, row)
        require(reference.ordinary == old[2:] and reference.conditional == paid[2:], "Changed original +60 anchor")
    signal30 = clocks.new_context(path, clean, minute)
    active = clocks.shifted(path, signal30)
    evidence_steps = Counter()
    alternate, proof = clocks.settlement(path, clean, row, active, evidence_steps)
    require(
        len(active.ages) == bisect_right(path.ages, clocks.EARLY[-1])
        and active.states == path.states[: len(active.calls) + 1]
        and all(
            (bisect_left(path.ages, actual), bisect_right(path.ages, actual))
            == (bisect_left(active.ages, slot), bisect_right(active.ages, slot))
            for actual, slot in zip(clocks.EARLY, clocks.ORIGINAL, strict=True)
        )
        and (proof is not None) == expected["payments_used"]
        and active.eligible == expected["eligible30"],
        "Age translation lost a state, boundary, rank, or source receipt",
    )
    original = portable.Pair(*(clocks.trial(expected, 30, mode) for mode in (clocks.ORDINARY, clocks.PAYOUT)))
    if controls:
        require(portable.one(active, alternate, proof) == original, "Canonical +30 parity failed")
    claims = portable.evidence(active, alternate, proof) if proof is not None else ()
    evidence = next(iter(evidence_steps), "no_verified_source")
    require(len(evidence_steps) <= 1, "Ambiguous claim status")
    return active, alternate, claims, evidence, original


def canonical_comparison(local, known):
    require(all(local[k] == known[k] for k in QUOTE_FIELDS[:-1])
            and local["quoteable"] == known["quoteable"], "Generic path changed the canonical decision")
    if not local["quoteable"]:
        return "unavailable"
    if local["low"] is None:
        return "both_open" if known["low"] is None else "generic_open"
    if known["low"] is None:
        return "canonical_open"
    if local["misses"] != known["misses"]:
        return "disputed_refusals"
    if not known["low"] <= local["low"] <= local["high"] <= known["high"]:
        return "disputed_endpoints"
    if not set(local["selected_exits"]) <= set(known["selected_exits"]):
        return "disputed_route"
    return "exact_match" if (local["low"], local["high"]) == (known["low"], known["high"]) else "inside_canonical_box"


def disputed_certificate(box, reason):
    return box | {
        "status": "disputed", "comparison": reason, "low": None, "high": None,
        "lower20": None, "upper20": None, "severe_low": None, "severe_high": None,
    }


def interval_for(path, claims, size, exact):
    enclosure = interval.result(path, claims, size)
    out = enclosure | {"selected_exits": [PHYSICAL_EXITS[t] for t in enclosure["selected_exits"]]}
    if not all(out[k] == exact[k] for k in QUOTE_FIELDS):
        return disputed_certificate(out, "disputed_entry")
    if out["low"] is None:
        return out | {"comparison": "certificate_open"}
    if not set(exact["selected_exits"]) <= set(out["selected_exits"]):
        return disputed_certificate(out, "disputed_route")
    if exact["low"] is not None:
        if not out["low"] <= exact["low"] <= exact["high"] <= out["high"]:
            return disputed_certificate(out, "disputed_endpoints")
        return out | {"comparison": "encloses_exact"}
    return out | {"comparison": "complete_box"}


def withhold(exact, size, reason):
    return head(exact | {"status": "disputed", "low": None, "high": None, "source": "withheld",
                         "open_reasons": sorted({*exact["open_reasons"], reason})}, size)


def fixed_controls(path, size, checks):
    """Check ordinary fixed exits through the independent frozen rational grid."""
    for age in PHYSICAL_EXITS:
        candidate = exact_outcome(path, size, (), age)
        window = portable.clock.Window(path, age)
        before = portable.clock.prior.amount(window, size, Counter(checked=256))
        final = portable.clock.engine.amount(window, size, before, Counter())
        cap_id = adaptive.grid.CAPS.index(adaptive.rb.CAP)
        fixed = final[cap_id]
        if not candidate["quoteable"]:
            require(not fixed.allowed, "Fixed ordinary reference changed quoteability")
            checks["fixed_unavailable"] += 1
            continue
        require(fixed.allowed and (fixed.min_out, fixed.visible, fixed.blocked) == (
            candidate["min_out"], candidate["visible"], candidate["blocked"]), "Fixed path changed 5% quote")
        if candidate["low"] is None or fixed.low is None:
            key = "fixed_both_open" if candidate["low"] is None and fixed.low is None else "fixed_one_open"
        else:
            valid = (
                candidate["misses"] * fixed.ranks == fixed.misses * candidate["entries"]
                and fixed.low <= candidate["low"] <= candidate["high"] <= fixed.high
            )
            key = "fixed_finite_enclosed" if valid else "fixed_dispute"
        checks[key] += 1


def one(job):
    task, expected, controls = job
    active, alternate, claims, evidence, original = native_paths(task, expected, controls)
    checks = Counter({
        f"physical_tie_{age}": int(bisect_left(active.ages, slot) != bisect_right(active.ages, slot))
        for age, slot in zip(clocks.EARLY, clocks.ORIGINAL, strict=True)
    })
    exacts = {}
    for size in adaptive.SIZES:
        ordinary = exact_outcome(active, size, ())
        alternative = exact_outcome(alternate, size, claims) if alternate is not None else ordinary
        require(
            ordinary["quoteable"] == alternative["quoteable"]
            and all(ordinary[k] == alternative[k] for k in QUOTE_FIELDS[:-1]),
            "Settlement changed the decision quote or entry rank count",
        )
        working, working_path, working_claims = alternative, alternate or active, claims
        label_source = "conditional_exact" if alternate is not None else "ordinary_exact"
        if ordinary["low"] is not None:
            if alternative["low"] is not None and (ordinary["low"], ordinary["high"], ordinary["misses"]) != (
                alternative["low"], alternative["high"], alternative["misses"]
            ):
                checks[f"{size}/settlement_overlap_dispute"] += 1
                working = withhold(alternative, size, "ordinary_conditional_conflict")
                label_source = "withheld"
            elif alternative["low"] is None:
                working, working_path, working_claims = ordinary, active, ()
                label_source = "ordinary_exact"
        budget_only = working["open_reasons"] == ["budget"]
        box = None
        if budget_only:
            require(working["nodes"] == adaptive.BUDGET and working["status"] == "unknown", "False budget-only case")
            box = interval_for(working_path, working_claims, size, working)
            if box["comparison"].startswith("disputed"):
                working = withhold(working, size, box["comparison"])
                label_source = "withheld"
        if controls:
            fixed_controls(active, size, checks)
            if working["low"] is not None:
                compare = interval_for(working_path, working_claims, size, working)["comparison"]
                checks[f"{size}/pilot_box/{compare}"] += 1
        top = working
        if box is not None and box["comparison"] == "complete_box":
            top = head(working | {
                "status": "bounded", "low": box["low"], "high": box["high"],
                "selected_exits": box["selected_exits"], "open_reasons": [],
            }, size)
            label_source = "reserve_interval"
        compare = None
        anchor_ordinary = None
        if size == TON:
            anchor_ordinary, top = map(source_outcome, original)
            compare = {
                "ordinary": canonical_comparison(ordinary, anchor_ordinary),
                "conditional": canonical_comparison(alternative, top),
            }
            for mode, value in compare.items():
                checks[f"{size}/{mode}/{value}"] += 1
            if box is not None and box["comparison"] == "complete_box" and top["low"] is not None:
                # Both methods are enclosures. An overlap is necessary; incompatible
                # reserve boxes remain visible as disputes and never modify the anchor.
                if max(top["low"], box["low"]) > min(top["high"], box["high"]):
                    box = disputed_certificate(box, "disputed_canonical_box")
                    checks[f"{size}/disputed_canonical_box"] += 1
            label_source = "canonical_early_clock"
        exacts[str(size)] = top | {
            "source": label_source,
            "exact": alternative,
            "ordinary": anchor_ordinary if size == TON else ordinary,
            "generic_ordinary": ordinary if size == TON else None,
            "certificate": box,
            "anchor_comparison": compare,
        }
    t0 = expected["t0"]
    data = {k: expected[k] for k in ("key", "t0", "creator", "period")}
    data.update(
        decision_ts=t0 + clocks.EARLY[0], entry_ts=t0 + clocks.EARLY[1],
        available=t0 + END, settlement=evidence, sizes=exacts,
    )
    return data, checks


def schedule_jobs(plan, selected):
    published = {row["key"]: row for row in clocks.load(expected=plan["sources"][ANCHOR])}
    target = pilot_keys(published.values(), plan["pilot"]) if selected == "pilot" else set(published)
    observed = set()
    for task in clocks.jobs():
        key = task[4].key
        if key in target:
            require(key not in observed, "Repeated task key")
            observed.add(key)
            yield task, published[key], selected == "pilot"
    require(observed == target, "Missing scheduled source launch")


def batch(jobs):
    return [one(job) for job in jobs]


def calculate(jobs, workers):
    if workers == 1:
        yield from map(one, jobs)
        return
    # One child and the caller are the two computational processes. Wait for
    # each preceding batch before publishing its results so order never changes.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        while first := tuple(islice(jobs, 8)):
            pending = pool.submit(batch, first)
            second = batch(islice(jobs, 8))
            yield from pending.result()
            yield from second


def track(summary, row):
    scopes = ["all"]
    if row["period"] is not None:
        scopes.append("held")
        if row["period"].startswith("dec"):
            scopes.append("held_december")
    for scope in scopes:
        cohort = summary[scope]
        cohort["n"] += 1
        cohort["settlement"][row["settlement"]] += 1
        for size, x in row["sizes"].items():
            size_stats = cohort["sizes"][size]
            size_stats["status"][x["status"]] += 1
            size_stats["source"][x["source"]] += 1
            numbers = size_stats["counts"]
            for k, condition in (
                ("quoteable", x["quoteable"]),
                ("blocked", x["blocked"]),
                ("visible", x["visible"]),
                ("finite", x["low"] is not None),
                ("lower20", x["lower20"]),
                ("upper20", x["upper20"]),
                ("severe_low", x["severe_low"]),
                ("severe_high", x["severe_high"]),
                ("ordinary_unknown", x["ordinary"]["status"] == "unknown"),
                ("generic_exact_unknown", x["exact"]["status"] == "unknown"),
                ("early_only_finite", x["low"] is not None and x["selected_exits"] == [95]),
                ("late_only_finite", x["low"] is not None and x["selected_exits"] == [215]),
                ("both_finite", x["low"] is not None and x["selected_exits"] == [95, 215]),
            ):
                numbers[k] += int(bool(condition))
            if x["quoteable"]:
                numbers["entry_ranks"] += x["entries"]
                numbers["confirmed_refused_ranks"] += x["misses"]
            if x["certificate"] is not None:
                size_stats["certificate"][x["certificate"]["comparison"]] += 1


def names(mode):
    prefix = "pilot_" if mode == "pilot" else ""
    return tuple(BASE / f"{prefix}{name}" for name in ("report.json", "rows.jsonl.gz", "seal.json"))


def open_panel(mode, expected):
    spec = design()
    report_file, row_file, seal_file = names(mode)
    proof = read(seal_file, expected)
    report = read(report_file, proof["report"])
    raw = unzip(row_file, RAW_LIMIT)
    require(
        proof["code"] == digest(__file__)
        and PLAN == proof["plan"] == report["plan"]
        and proof["mode"] == report["mode"] == mode
        and proof["rows"] == report["rows"] == sha256(raw).hexdigest()
        and digest(row_file) == proof["gzip"]
        and proof["clock_seal"] == spec["sources"][ANCHOR]
        and not (proof["execution_allowed"] or report["execution_allowed"]),
        "Unsealed early adaptive size panel",
    )
    table = {}
    for line in raw.splitlines():
        row = json.loads(line)
        t0, key = row["t0"], row["key"]
        require(
            key not in table and len(key) == 64
            and row["available"] == t0 + END < PROTECTED
            and row["decision_ts"] == t0 + clocks.EARLY[0]
            and row["entry_ts"] == t0 + clocks.EARLY[1]
            and set(row["sizes"]) == {str(z) for z in adaptive.SIZES},
            "Bad early panel identity, chronology, or stake grid",
        )
        table[key] = row
    require(len(table) == report["n"] and (mode != "full" or len(table) == clocks.N), "Changed panel size")
    return table, report


def load(*, expected):
    """Return the sealed full population, indexed by SHA-256 of uppercase jetton address."""
    require(isinstance(expected, str) and len(expected) == 64, "An exact full-panel seal pin is required")
    return open_panel("full", expected)[0]


def summarize(plan, mode, workers, destination, pilots):
    hashes, checks = sha256(), Counter()
    summary = {
        k: {
            "n": 0,
            "settlement": Counter(),
            "sizes": {str(z): {m: Counter() for m in ("status", "source", "certificate", "counts")}
                      for z in adaptive.SIZES},
        }
        for k in ("all", "held", "held_december")
    }
    n, latest = 0, 0
    matched = set()
    with gzip.GzipFile(filename="", mode="wb", fileobj=destination, mtime=0) as output:
        for row, compared in calculate(schedule_jobs(plan, mode), workers):
            if row["key"] in pilots:
                require(row == pilots[row["key"]], "Pilot row changed during full build")
                matched.add(row["key"])
            serialized = encode(row)
            hashes.update(serialized)
            output.write(serialized)
            track(summary, row)
            checks.update(compared)
            n += 1
            latest = max(latest, row["available"])
            if n % 1000 == 0:
                print(f"{mode} {n} historical launches", flush=True)
    require(matched == pilots.keys() and n == summary["all"]["n"], "Full build lost a pilot row")
    if mode == "full":
        require(n == clocks.N and summary["held"]["n"] == clocks.N_TEST, "Changed full archive scope")
    blocking = sum(
        value for key, value in checks.items()
        if key == "fixed_dispute" or "/pilot_box/disputed" in key
    )
    return {
        "plan": PLAN,
        "historical_only": True,
        "execution_allowed": False,
        "mode": mode,
        "n": n,
        "latest_maturity": iso(latest),
        "published_pilot_parity": len(matched),
        "scopes": summary,
        "checks": checks,
        "pilot_blocking_disagreements": blocking,
        "rows": hashes.hexdigest(),
    }


def run(mode, build, workers):
    from ton_ml_window import save

    plan = design()
    report_file, row_file, seal_file = names(mode)
    pilots, pilot_seal = {}, None
    if mode == "full":
        pilot_seal = digest(names("pilot")[-1])
        pilots, audit = open_panel("pilot", pilot_seal)
        require(not audit["pilot_blocking_disagreements"], "Resolve independent pilot disagreements first")
    with TemporaryDirectory(prefix=".early-size-", dir=BASE) as temp:
        raw = Path(temp) / "rows.jsonl.gz"
        with raw.open("wb") as stream:
            report = summarize(plan, mode, workers, stream, pilots)
        body = encode(report, pretty=True)
        proof = {
            "plan": PLAN,
            "code": digest(__file__),
            "report": sha256(body).hexdigest(),
            "rows": report["rows"],
            "gzip": digest(raw),
            "mode": mode,
            "clock_seal": plan["sources"][ANCHOR],
            "pilot_seal": pilot_seal,
            "execution_allowed": False,
            "historical_only": True,
        }
        if build:
            save(report_file, body)
            save(row_file, raw.read_bytes())
            save(seal_file, encode(proof, pretty=True))
        require(
            read(seal_file) == proof and report_file.read_bytes() == body
            and digest(row_file) == proof["gzip"],
            "Different cold panel replay",
        )
    print(mode, report["n"], "seal", digest(seal_file), flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("pilot", "verify-pilot", "build", "verify"):
        mode.add_argument("--" + action, action="store_true")
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    selected = "pilot" if args.pilot or args.verify_pilot else "full"
    run(selected, args.pilot or args.build, args.workers)
