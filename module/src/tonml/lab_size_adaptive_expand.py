"""Reproduce the registered size pilot across disjoint historical launches."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from time import perf_counter

from . import lab_size_adaptive as pilot
from .core import HOME, TON, digest, encode, read, require, utc
from .price_assess import unzip

BASE = HOME / "lab_size_adaptive_expand"
PLAN = "dec9f86ee815594e01d319ca77050950bb61b6cdd4a4461d2a3672e06cbbc153"
STRATA = (*pilot.FOLDS, "dec24")
DEC_START = utc("2026-12-24")
DEC_END = utc("2026-12-28")


def plan():
    spec = read(BASE / "plan.json", PLAN)
    closed = read(pilot.BASE / "seal.json", spec["pilot_seal"])
    require(
        spec["pilot_code"] == digest(pilot.__file__)
        and closed["plan"] == pilot.PLAN
        and closed["roster"] == spec["pilot_roster"]
        and spec["baseline"] == pilot.r1.SEAL
        and spec["execution_allowed"] is closed["execution_allowed"] is False,
        "Changed sealed pilot or expansion plan",
    )
    skipped = read(pilot.BASE / "roster.json", spec["pilot_roster"])
    require(len(skipped) == 60, "Incomplete pilot exclusions")
    return {r["key"] for r in skipped}


def roster(skipped):
    root, seal = pilot.r1.release()
    raw = unzip(root / "scores.csv.gz", 15_000_000)
    require(sha256(raw).hexdigest() == seal["scores"], "Changed original held membership")
    cohorts = {f: [] for f in STRATA}
    for r in csv.DictReader(io.StringIO(raw.decode())):
        fold, key = r["period"], r["key"]
        if fold not in cohorts or key in skipped:
            continue
        t0 = int(r["t0"])
        require(
            pilot.rb.allowed(t0)
            and int(r["cutoff"]) <= t0
            and ((DEC_START <= t0 < DEC_END) if fold == "dec24" else t0 < utc("2026-11-28")),
            "Outside the declared old dates",
        )
        cohorts[fold].append(dict(key=key, t0=t0, fold=fold))
    sample = cohorts.pop("dec24")
    require(len(sample) == 855, "Dec24 must keep the entire frozen cohort")
    for period, group in cohorts.items():
        require(len(group) >= 30, f"Insufficient earlier history in {period}")
        ordered = sorted(
            group, key=lambda x: sha256(("size-adaptive-expanded-v1:" + x["key"]).encode()).hexdigest()
        )
        sample.extend(ordered[:30])
    keys = {r["key"] for r in sample}
    require(
        len(sample) == len(keys) == 1005 and not keys & skipped, "Overlapping or incomplete expansion"
    )
    return sorted(sample, key=lambda x: (x["t0"], x["key"]))


def compare(cell, anchor, size, mode, key, checks, disputes):
    try:
        pilot.compare(cell, anchor, size, mode, checks, key)
    except ValueError as fault:
        checks[f"{size}/{mode}/disagreement"] += 1
        disputes.append(
            dict(
                size=size,
                mode=mode,
                error=str(fault),
                local=dict(status=cell["status"], low=cell["low"], high=cell["high"]),
                anchor=dict(status=anchor.status, low=anchor.low, high=anchor.high),
            )
        )


def without_cash(cell):
    return cell | dict(
        status="disputed",
        low=None,
        high=None,
        lower20=None,
        upper20=None,
        visible=cell.get("visible", False),
        blocked=cell.get("blocked", False),
        open_reasons=sorted(set(cell.get("open_reasons", ())) | {"anchor_disagreement"}),
    )


def score_launch(task):
    source, pinned = task
    key = source["key"]
    path, claims, (t0, fixed), adaptive = pinned
    require(t0 == adaptive.t0 == source["t0"] == path.signal["t0"], "Unpaired historical path")
    sizes, disputed, checks = {}, [], Counter()
    for size in pilot.SIZES:
        outcomes = pilot.outcomes(path, size, claims)
        i = len(pilot.grid.CAPS) * pilot.grid.SIZES.index(size) + pilot.grid.CAPS.index(pilot.rb.CAP)
        compare(outcomes["late245"], fixed[i], size, "grid245", key, checks, disputed)
        if size == TON:
            for mode, anchor in zip(
                pilot.MODES,
                (adaptive.outcome, adaptive.early, adaptive.late),
                strict=True,
            ):
                compare(outcomes[mode], anchor, size, mode, key, checks, disputed)
        invalid = {r["mode"] for r in disputed if r["size"] == size}
        if "grid245" in invalid:
            invalid.add("late245")
        for mode, age in (("early125", 125), ("late245", 245)):
            if mode in invalid and age in outcomes["adaptive"].get("selected_exits", ()):
                invalid.add("adaptive")
        sizes[str(size)] = {
            tag: without_cash(cell) if tag in invalid else cell for tag, cell in outcomes.items()
        }
    return dict(source, verified_payout=bool(claims), sizes=sizes, disagreements=disputed), checks


def scope(rows, checks):
    measures = pilot.report(rows, checks)["by_size"]
    total = len(rows)
    for size in pilot.SIZES:
        for mode in pilot.MODES:
            cells = [r["sizes"][str(size)][mode] for r in rows]
            row = measures[str(size)][mode]
            counts = dict.fromkeys(
                ("unavailable", "miss", "strict", "bounded", "unknown", "disputed"), 0
            )
            counts.update(row["status"])
            opened = counts["unknown"] + counts["disputed"]
            payable = total - counts["unavailable"]
            row.update(
                status=counts,
                finite=counts["miss"] + counts["strict"] + counts["bounded"],
                open=opened,
                open_rate=opened / payable if payable else None,
                early_only=sum(c.get("selected_exits") == [125] for c in cells),
                late_only=sum(c.get("selected_exits") == [245] for c in cells),
                both_choices=sum(c.get("selected_exits") == [125, 245] for c in cells),
                both_choices_finite=sum(
                    c.get("selected_exits") == [125, 245] and c["low"] is not None for c in cells
                ),
                sum_exact_work=sum(c.get("nodes", 0) for c in cells),
                beyond_threshold_only_if_supported=row["upper20"] - row["lower20"],
            )
    return dict(
        launches=total,
        verified_payout=sum(r["verified_payout"] for r in rows),
        disputed_launches=sum(bool(r["disagreements"]) for r in rows),
        common_adaptive_size_eligibility=sum(
            all(r["sizes"][str(z)]["adaptive"]["status"] != "unavailable" for z in pilot.SIZES)
            for r in rows
        ),
        common_finite_adaptive=sum(
            all(r["sizes"][str(z)]["adaptive"]["low"] is not None for z in pilot.SIZES) for r in rows
        ),
        published_comparisons=dict(checks),
        by_size=measures,
    )


def grouped(results):
    groups = {f: [] for f in (*STRATA, "earlier", "all")}
    comparisons = {f: Counter() for f in groups}
    for row, checks in results:
        tags = [row["fold"], "all"]
        if row["fold"] != "dec24":
            tags.append("earlier")
        for tag in tags:
            groups[tag].append(row)
            comparisons[tag].update(checks)
    return {tag: scope(rows, comparisons[tag]) for tag, rows in groups.items()}


def deliver(*, build=False, workers=6):
    sample = roster(plan())
    frozen = encode(sample, pretty=True)
    roster_path = BASE / "roster.json"
    if build and not roster_path.exists():
        with roster_path.open("xb") as file:
            file.write(frozen)
    require(roster_path.read_bytes() == frozen, "Changed preregistered archive membership")
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
    start = perf_counter()
    archive = pilot.pinned_inputs(sample)
    ready = perf_counter()
    jobs = ((r, archive[r["key"]]) for r in sample)
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for n, result in enumerate(pool.map(score_launch, jobs, chunksize=4), 1):
            results.append(result)
            if n % 100 == 0:
                print(f"{n}/{len(sample)} historical launches computed", flush=True)
    completed = perf_counter()
    rows = [r for r, _ in results]
    require(
        [r["key"] for r in rows] == [r["key"] for r in sample],
        "Historical output order changed",
    )
    report = dict(
        plan=PLAN,
        historical_only=True,
        execution_allowed=False,
        scopes=grouped(results),
    )
    frames = b"".join(encode(r) for r in rows)
    raw = encode(report, pretty=True)
    seal = dict(
        plan=PLAN,
        execution_allowed=False,
        labels=sha256(frames).hexdigest(),
        report=sha256(raw).hexdigest(),
        roster=sha256(frozen).hexdigest(),
    )
    if build:
        for name, body in (
            ("labels.jsonl.gz", gzip.compress(frames, 5, mtime=0)),
            ("report.json", raw),
            ("seal.json", encode(seal, pretty=True)),
        ):
            with (BASE / name).open("xb") as file:
                file.write(body)
    require(
        read(BASE / "seal.json") == seal
        and (BASE / "report.json").read_bytes() == raw
        and unzip(BASE / "labels.jsonl.gz", 20_000_000) == frames,
        "Extended size replay differs from the sealed result",
    )
    print(
        f"Archive load {ready - start:.2f}s, {workers} processes {completed - ready:.2f}s, "
        f"total {perf_counter() - start:.2f}s"
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    require(args.workers > 0, "Expected at least one worker")
    result = deliver(build=args.build, workers=args.workers)
    for where in ("all", "earlier", "dec24"):
        print(where)
        scope_result = result["scopes"][where]
        for size in pilot.SIZES:
            val = scope_result["by_size"][str(size)]["adaptive"]
            print(size, val["lower20"], val["status"], val["opened"])
