"""Export an offline label panel for the complete modern R1 archive."""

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
from . import lab_size_adaptive_expand as expand
from . import pulse_memory as memory
from . import pulse_memory_data
from . import trigger_net_data as trigger_data
from .core import END, HOME, TON, digest, encode, iso, read, require
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_size_adaptive_full"
PLAN = "163262a9c4117e8df3e903270dcc33df8ec8870276c1fa41a60060fd23f847db"
LIMIT = 110_000_000
ANCHOR = str(TON)


def plan():
    spec = read(BASE / "plan.json", PLAN)
    sample = read(pilot.BASE / "seal.json", spec["pilot_seal"])
    previous = read(expand.BASE / "seal.json", spec["expansion_seal"])
    require(
        spec["baseline"] == pilot.r1.SEAL
        and spec["pilot_code"] == digest(pilot.__file__)
        and spec["expansion_code"] == digest(expand.__file__)
        and sample["plan"] == pilot.PLAN
        and previous["plan"] == expand.PLAN
        and spec["execution_allowed"]
        is sample["execution_allowed"]
        is previous["execution_allowed"]
        is False,
        "Changed immutable full-panel dependencies",
    )
    return sample, previous


def roster():
    folder, sealed = pilot.r1.release()
    training = read(folder / "training.json", sealed["training"])
    cutoffs = {k: v["cutoff"] for k, v in sorted(training.items(), key=lambda item: item[1]["cutoff"])}
    raw = unzip(folder / "scores.csv.gz", 15_000_000)
    require(sha256(raw).hexdigest() == sealed["scores"], "Changed held chronology")
    held = {
        r["key"]: (r["period"], int(r["t0"]), int(r["cutoff"]))
        for r in csv.DictReader(io.StringIO(raw.decode()))
    }
    require(len(held) == 9886, "Unexpected held population")
    clocks = pulse_memory_data.requests()
    rows = []
    train_counts, held_counts = Counter(), Counter()
    for state in pilot.curve.rows():
        address = state["jetton"]
        t0, factory = clocks[address]
        key = sha256(address.upper().encode()).hexdigest()
        allowed = pilot.curve.eligible(state, TON)
        period, archived_time, held_cut = held.pop(key, (None, t0, 0))
        require(
            archived_time == t0 == state["t0"]
            and pilot.rb.allowed(t0)
            and factory <= t0
            and (not allowed or memory.midnight(t0) < factory)
            and (period is None or cutoffs[period] == held_cut <= t0 and allowed),
            "Missing factory timing or changed pre-decision market eligibility",
        )
        available = t0 + END
        training_folds = [name for name, cut in cutoffs.items() if allowed and available <= cut]
        require(period not in training_folds, "A held outcome appears in its own training fold")
        rows.append(
            dict(
                key=key,
                t0=t0,
                factory_utc=factory,
                decision=t0 + 60,
                available=available,
                source_split=state["split"],
                held_period=period,
                training_folds=training_folds,
                r1_eligible=allowed,
                outside_r1_reason=None if allowed else "anchor_1ton_unavailable",
            )
        )
        train_counts.update(training_folds)
        if period is not None:
            held_counts[period] += 1
    require(
        not held
        and len(rows) == len({r["key"] for r in rows}) == 14329
        and sum(r["r1_eligible"] for r in rows) == 14315
        and all(train_counts[k] == m["n"] and held_counts[k] == m["held"] for k, m in training.items()),
        "Source membership or mature fold counts differ from the original fits",
    )
    rows.sort(key=lambda r: (r["t0"], r["key"]))
    folds = {
        name: dict(cutoff=cut, cutoff_utc=iso(cut), train=train_counts[name], held=held_counts[name])
        for name, cut in cutoffs.items()
    }
    return rows, folds


def add_endpoints(cell, amount):
    low, high = cell["low"], cell["high"]
    require(
        (low is None) == (high is None) == (cell["status"] in ("unknown", "unavailable", "disputed"))
        and (low is None or low <= high)
        and (cell["status"] != "miss" or low == high == 0),
        "Status and monetary support disagree",
    )
    require(
        cell["lower20"] == (None if low is None else 5 * low >= amount)
        and cell["upper20"] == (None if high is None else 5 * high >= amount),
        "Changed adaptive trigger threshold",
    )
    return cell | dict(
        severe_low=None if high is None else 5 * high <= -amount,
        severe_high=None if low is None else 5 * low <= -amount,
    )


def normalized_trial(cell, amount):
    support = {
        "unavailable": "outside_decision_support",
        "miss": "refused",
        "strict": "exact",
        "bounded": "exact",
        "unknown": "open",
        "disputed": "disputed",
    }
    return add_endpoints(cell, amount) | dict(
        entries=cell.get("entries"),
        misses=cell.get("misses", 0),
        open_reasons=cell.get("open_reasons", []),
        selected_exits=cell.get("selected_exits", []),
        nodes=cell.get("nodes", 0),
        support=support[cell["status"]],
    )


def anchor_card(published):
    q, orig = published.outcome, published.early
    cash = dict(
        status=q.status,
        low=q.low,
        high=q.high,
        lower20=None if q.low is None else 5 * q.low >= TON,
        upper20=None if q.high is None else 5 * q.high >= TON,
    )
    return add_endpoints(cash, TON) | dict(
        quoteable=q.allowed,
        blocked=orig.blocked,
        visible=orig.visible,
        min_out=orig.min_out,
        entries=q.entries,
        misses=q.misses,
        trigger=q.trigger,
        prefix=q.prefix,
        support=q.support,
    )


def one(task):
    row, checks = expand.score_launch(task)
    original = task[1][3]
    sizes = {}
    for amount in pilot.SIZES:
        original_size = row["sizes"][str(amount)]
        details = original_size["adaptive"]
        allowed = pilot.curve.eligible(task[1][0].signal, amount)
        sizes[str(amount)] = dict(
            quoteable=allowed,
            visible=details.get("visible", False) if allowed else False,
            blocked=details.get("blocked") if allowed else None,
            min_out=details.get("min_out") if allowed else None,
            **{name: normalized_trial(cell, amount) for name, cell in original_size.items()},
        )
    row["sizes"] = sizes
    row["r1_anchor"] = anchor_card(original)
    require(row["r1_eligible"] == original.outcome.allowed, "Changed original R1 quoteability")
    return row, checks


def score(population, workers):
    then = perf_counter()
    pinned = pilot.pinned_inputs(population)
    loaded = perf_counter()
    jobs = ((r, pinned[r["key"]]) for r in population)
    outputs = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as workers_pool:
        for n, result in enumerate(workers_pool.map(one, jobs, chunksize=8), 1):
            outputs.append(result)
            if n % 2000 == 0:
                print(f"{n}/{len(population)} historical launches computed", flush=True)
    print(f"Inputs {loaded - then:.2f}s; {workers} processes {perf_counter() - loaded:.2f}s", flush=True)
    return outputs


def previous_samples(rows, sample_seal, expansion_seal):
    lookup = {r["key"]: r for r in rows}
    small = read(pilot.BASE / "labels.json", sample_seal["labels"])
    raw = unzip(expand.BASE / "labels.jsonl.gz", 20_000_000)
    require(sha256(raw).hexdigest() == expansion_seal["labels"], "Changed prior expansion predictions")
    earlier = [decode(s) for s in raw.splitlines()]
    for p in (*small, *earlier):
        found = lookup[p["key"]]
        require(
            found["t0"] == p["t0"] and found["verified_payout"] == p["verified_payout"],
            "Payout provenance differs",
        )
        require(
            all(
                {k: found["sizes"][z][mode][k] for k in old} == old
                for z, policy in p["sizes"].items()
                for mode, old in policy.items()
            ),
            "A previous cohort changed on recomputation",
        )
    return dict(pilot=len(small), earlier_expansion=len(earlier))


def input_parity(rows):
    original = {x["key"]: x for x in trigger_data.archive()}
    clocks = pulse_memory_data.requests()
    for row in rows:
        p = row["r1_anchor"]
        if not row["r1_eligible"]:
            require(row["key"] not in original and not p["quoteable"], "Unexpected anchor training row")
            continue
        old = original.pop(row["key"])
        q = row["sizes"][ANCHOR]
        require(
            old["t0"] == row["t0"]
            and old["available"] == row["available"] == row["t0"] + END
            and old["period"] == row["source_split"]
            and clocks[old["jetton"]] == (row["t0"], row["factory_utc"])
            and len(old["inputs"]) == 56
            and old["obs"]["visible"] == p["visible"] == q["visible"]
            and old["obs"]["blocked"] == p["blocked"] == q["blocked"]
            and old["bounds"] == (p["low"], p["high"])
            and old["evidence"] == p["status"]
            and bool(p["lower20"]) == bool(pilot.r1.v.MATRIX[old["target"][0]][2])
            and bool(p["severe_low"]) == bool(pilot.r1.v.MATRIX[old["target"][0]][4]),
            f"Original R1 input alignment differs for {row['key'][:12]}",
        )
    require(not original, "Missing training examples")
    return 14315


def analyses(group):
    checks = Counter()
    for _, status in group:
        checks.update(status)
    rows = [r for r, _ in group]
    result = expand.scope(rows, checks)
    for amount in pilot.SIZES:
        for mode in pilot.MODES:
            cells = [r["sizes"][str(amount)][mode] for r in rows]
            result["by_size"][str(amount)][mode].update(
                severe_lower=sum(r["severe_low"] is True for r in cells),
                severe_upper=sum(r["severe_high"] is True for r in cells),
            )
    strongest = [(r["sizes"][ANCHOR]["adaptive"], r["r1_anchor"]) for r in rows]
    result["r1_adaptive_parity"] = dict(
        status_match=sum(a["status"] == b["status"] for a, b in strongest),
        cash_endpoints_match=sum(
            a["low"] is not None and (a["low"], a["high"]) == (b["low"], b["high"]) for a, b in strongest
        ),
        original_confirmed_up20=sum(b["lower20"] is True for _, b in strongest),
        local_confirmed_up20=sum(a["lower20"] is True for a, _ in strongest),
        original_confirmed_local_open=sum(
            b["lower20"] is True and a["low"] is None for a, b in strongest
        ),
        local_confirmed_original_open=sum(
            a["lower20"] is True and b["low"] is None for a, b in strongest
        ),
        both_finite_lower20_disagreement=sum(
            a["low"] is not None and b["low"] is not None and a["lower20"] != b["lower20"]
            for a, b in strongest
        ),
    )
    return result


def raw_rows(items):
    return b"".join(encode(r) for r in items)


def read_panel(*, expected=None):
    """Iterate the sealed raw JSONL in original chronology."""
    spec = read(BASE / "seal.json", expected)
    require(spec["plan"] == PLAN and spec["execution_allowed"] is False, "Unknown full panel release")
    raw = unzip(BASE / "labels.jsonl.gz", LIMIT)
    require(
        sha256(raw).hexdigest() == spec["labels"] and raw.count(b"\n") == 14329, "Changed label payload"
    )
    for line in raw.splitlines():
        yield decode(line)


def deliver(*, build=False, workers=6):
    started = perf_counter()
    sample, expansion = plan()
    members, folds = roster()
    ordered = raw_rows(members)
    frozen = BASE / "roster.jsonl.gz"
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
        if not frozen.exists():
            with frozen.open("xb") as file:
                file.write(gzip.compress(ordered, 5, mtime=0))
    require(unzip(frozen, LIMIT) == ordered, "Pre-registered full roster changed")
    result = score(members, workers)
    rows = [r for r, _ in result]
    require([r["key"] for r in rows] == [r["key"] for r in members], "Chronological output changed")
    previous = previous_samples(rows, sample, expansion)
    aligned = input_parity(rows)
    levels = dict(
        all=result,
        r1_eligible=[x for x in result if x[0]["r1_eligible"]],
        outside_r1=[x for x in result if not x[0]["r1_eligible"]],
        held=[x for x in result if x[0]["held_period"] is not None],
    )
    levels.update({k: [r for r in result if r[0]["held_period"] == k] for k in folds if k != "final"})
    report = dict(
        plan=PLAN,
        execution_allowed=False,
        out_of_time_membership=folds,
        r1_input_rows_aligned=aligned,
        old_checks_reproduced=previous,
        all_dates_archived=True,
        scopes={k: analyses(v) for k, v in levels.items()},
    )
    labels = raw_rows(rows)
    summary = encode(report, pretty=True)
    seal = dict(
        plan=PLAN,
        execution_allowed=False,
        roster=sha256(ordered).hexdigest(),
        labels=sha256(labels).hexdigest(),
        report=sha256(summary).hexdigest(),
    )
    if build:
        for name, body in (
            ("labels.jsonl.gz", gzip.compress(labels, 5, mtime=0)),
            ("report.json", summary),
            ("seal.json", encode(seal, pretty=True)),
        ):
            with (BASE / name).open("xb") as file:
                file.write(body)
    require(
        read(BASE / "seal.json") == seal
        and (BASE / "report.json").read_bytes() == summary
        and unzip(BASE / "labels.jsonl.gz", LIMIT) == labels,
        "Full size panel differs from the lock",
    )
    print(f"Full replay verified in {perf_counter() - started:.2f}s", flush=True)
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
    for group in ("all", "r1_eligible", "outside_r1", "held"):
        print(group, result["scopes"][group]["r1_adaptive_parity"])
        for amount, row in result["scopes"][group]["by_size"].items():
            a = row["adaptive"]
            print(amount, a["lower20"], a["severe_lower"], a["status"])
