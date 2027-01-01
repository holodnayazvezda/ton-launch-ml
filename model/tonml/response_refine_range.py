"""Second, separate overlay of certified outer bounds on all 14,329 original launches."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from itertools import product

from . import response_bounds as rb
from . import response_refine as previous
from . import response_refine_engine as exact
from . import response_refine_range_engine as cover
from .core import TON, digest, encode, put, read, require, save

BASE = previous.BASE
PLAN = "c28f86e98d3d7b5bbdb7b1340712871c4094e815284a40cde93faef7df70c1d5"
SEAL = "ea1139f6b92fca8f277223353d19479072dc711e41f6e320fd636635ff64e93e"
LABELS = BASE / "range_labels.jsonl.gz"


def design():
    spec = read(BASE / "range_plan.json", PLAN)
    previous.design()
    require(
        spec["schema"] == "ton-response-refine-range-1"
        and spec["inputs"] == {"exact": previous.SEAL, "response": rb.SEAL}
        and spec["clock"] == [rb.DECISION, rb.ENTRY, rb.EXIT]
        and spec["stake_nt"] == TON
        and spec["pair_cost_nt"] == rb.COST
        and spec["cap_bps"] == rb.CAP
        and spec["limits"] == {"boxes": cover.BOXES, "per_rank": cover.RANK, "per_launch": cover.LAUNCH}
        and spec["execution_allowed"] is False,
        "Range design changed",
    )
    return spec


def intersect(a, b):
    if a[0] is None:
        return b
    if b[0] is None:
        return a
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    require(lo <= hi, "Independent enclosures contradict")
    return lo, hi


def calculate(path, label, first, checks):
    original = (label["low_nt"], label["high_nt"])
    prior = (first["low_nt"], first["high_nt"])
    row = {
        "jetton": label["jetton"],
        "t0": label["t0"],
        "base_status": label["status"],
        "base_low_nt": original[0],
        "base_high_nt": original[1],
        "prior_low_nt": prior[0],
        "prior_high_nt": prior[1],
        "low_nt": prior[0],
        "high_nt": prior[1],
        "proof": first["proof"],
        "ranks": label["ranks"],
        "conflict_ranks": first["conflict_ranks"],
        "unresolved_first_pass": sum(first["failure_counts"].values()),
        "recovered_ranks": 0,
        "fallbacks": {},
        "range_proof": "unchanged",
    }
    if not first["conflict_ranks"]:
        return row
    ework = exact.Work()
    work = cover.Work()
    errors = Counter()
    blocked = Counter()
    earlier = []
    bounds = []
    for i, j in product(path.indices(rb.ENTRY), path.indices(rb.EXIT)):
        out = path.at(i, j)
        old = path.enclose(i, j, out)
        status = (old.lower, old.upper)
        if out.reason not in ("minimum_changed", "seller_dependency"):
            earlier.append(status)
            bounds.append(status)
            continue
        direct = exact.refine(path, i, j, out, ework, inventory=False)
        grouped = cover.refine(path, i, j, out, work)
        if direct.reason == "complete":
            status = direct.low, direct.high
            if grouped.reason == "complete":
                require(
                    grouped.low <= direct.low <= direct.high <= grouped.high,
                    "Exact terminal cash escaped a grouped reserve enclosure",
                )
                checks["compared_exact"] += 1
                checks["distinct_exact"] += direct.distinct
                checks["matched_extrema"] += int((grouped.low, grouped.high) == status)
            else:
                checks["exact_kept_despite_open_cover"] += 1
            earlier.append(status)
            bounds.append(status)
            continue
        errors[direct.reason] += 1
        earlier.append(status)
        if grouped.reason != "complete" or direct.reason not in (
            "rank_limit",
            "state_limit",
            "launch_limit",
        ):
            blocked[grouped.reason if grouped.reason != "complete" else direct.reason] += 1
            bounds.append(status)
            continue
        new = intersect(status, (grouped.low, grouped.high))
        if old.reason is not None:
            require(
                old.reason in ("possible_graduation", "possible_exit_rounding", "infeasible_fixed_sale"),
                "Unverified procedure cannot receive bounds",
            )
        bounds.append(new)
        row["recovered_ranks"] += 1
        checks["narrower_rank"] += int(new != status)
    require(
        errors == first["failure_counts"]
        and exact.enclose(earlier) == prior
        and len(earlier) == len(bounds) == label["ranks"],
        "Different initial support",
    )
    lo, hi = exact.enclose(bounds)
    if lo is not None and (lo, hi) != prior:
        require(not label["misses"] or lo <= 0 <= hi, "Lost a possible rejection")
        row["range_proof"] = "newly_bounded" if prior[0] is None else "tightened"
        row["proof"] = "newly_bounded" if original[0] is None else "tightened"
        row.update(low_nt=lo, high_nt=hi)
    row["fallbacks"] = dict(blocked)
    checks.update(
        {"transitions": work.used, "stages": work.stages, "stages_with_many_boxes": work.compressed}
    )
    checks["peak"] = max(checks["peak"], work.peak)
    return row


def validate(label, first, row):
    previous.validate(label, first)
    require(
        all(
            row[k] == first[k]
            for k in (
                "jetton",
                "t0",
                "base_status",
                "base_low_nt",
                "base_high_nt",
                "ranks",
                "conflict_ranks",
            )
        )
        and row["unresolved_first_pass"]
        == sum(first["failure_counts"].values())
        == row["recovered_ranks"] + sum(row["fallbacks"].values()),
        "Unpaired range row",
    )
    prior = (first["low_nt"], first["high_nt"])
    now = (row["low_nt"], row["high_nt"])
    require((row["prior_low_nt"], row["prior_high_nt"]) == prior, "Broken first-pass link")
    if row["range_proof"] == "unchanged":
        require(prior == now and row["proof"] == first["proof"], "Unreported change")
        return
    require(
        row["recovered_ranks"] > 0
        and label["status"] in ("bounded", "unknown")
        and now != prior
        and type(now[0]) is type(now[1]) is int
        and -(TON + rb.COST) < now[0] <= now[1]
        and (not label["misses"] or now[0] <= 0 <= now[1]),
        "Unsafe endpoint update",
    )
    if prior[0] is None:
        require(
            row["range_proof"] == row["proof"] == "newly_bounded"
            and set(label["reason_counts"]).intersection(
                {"possible_graduation", "possible_exit_rounding", "infeasible_fixed_sale"}
            ),
            "Missing evidence is not an interval",
        )
    else:
        require(
            row["range_proof"] == "tightened" and prior[0] <= now[0] <= now[1] <= prior[1],
            "Widened exact result",
        )


def reconstruct(*, progress=False):
    from . import response_bounds_replay as base

    design()
    tape = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    labels = rb.rows()
    initial = previous.rows()
    states = base.c.rows()
    history = base.sizes.load_rows(size_nanoton=TON)
    checks = Counter()
    reference = Counter()
    results = []
    for n, (s, old, line, label, first) in enumerate(
        zip(states, history, tape.splitlines(), labels, initial, strict=True), 1
    ):
        path = base.Path(json.loads(line), s, old)
        require(path.response(reference) == label, "Original source replay differs")
        item = calculate(path, label, first, checks)
        validate(label, first, item)
        results.append(item)
        if progress and n % 1000 == 0:
            print(n, Counter(r["range_proof"] for r in results), dict(checks), flush=True)
    require(len(results) == rb.N and checks["peak"] <= cover.BOXES, "Invalid geometry count")
    return results, dict(checks)


def manifest():
    design()
    require(SEAL, "Unsealed range audit")
    card = read(BASE / "range_seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["n"] == rb.N
        and card["execution_allowed"] is False
        and card["previous"] == previous.SEAL,
        "Changed range release",
    )
    return card


def report():
    return read(BASE / "range_report.json", manifest()["report"])


def rows():
    raw = rb.unpack(LABELS, manifest()["labels"])
    results = [json.loads(line) for line in raw.splitlines()]
    for base, first, new in zip(rb.rows(), previous.rows(), results, strict=True):
        validate(base, first, new)
    return results


def verify(*, sources=False):
    from . import response_refine_range_stats as stats

    doc = report()
    results = rows()
    if sources:
        actual, checks = reconstruct()
        require(results == actual and doc["checks"] == checks, "Recomputed supports differ")
    require(stats.summary(results, doc["checks"]) == doc, "Historical precision changed")
    return doc


def publish(*, projected=None):
    from . import response_refine_range_stats as stats

    require(not SEAL and not (BASE / "range_seal.json").exists(), "Already frozen")
    results, checks = projected if projected is not None else reconstruct(progress=True)
    doc = stats.summary(results, checks)
    raw = rb.raw_labels(results)
    require(len(raw) <= rb.LIMIT, "Oversized range overlay")
    put(LABELS, gzip.compress(raw, compresslevel=5, mtime=0))
    save(BASE / "range_report.json", doc)
    card = {
        "plan": PLAN,
        "previous": previous.SEAL,
        "n": len(results),
        "report": digest(BASE / "range_report.json"),
        "labels": sha256(raw).hexdigest(),
        "execution_allowed": False,
    }
    save(BASE / "range_seal.json", card)
    print(digest(BASE / "range_seal.json"))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true", help="Recompute all reserve enclosures")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = verify(sources=args.sources)
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        from . import response_refine_stats as stats

        stats.show(doc)


if __name__ == "__main__":
    main()
