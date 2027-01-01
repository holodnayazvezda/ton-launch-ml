"""An immutable overlay of exact cancellation bounds. Conditional ledger estimates remain separate."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from . import response_bounds as rb
from . import response_refine_engine as engine
from . import return_dist_execution as diagnostics
from .core import HOME, TON, digest, encode, put, read, require, save

BASE = HOME / "response_refine"
PLAN = "98f6a2615d7e869556ad571bba8e27b163d78c0dcc2ab7dc94caa4423eb18d58"
SEAL = "fb301864f3e48cb2eabaf067fb07ba639fa7b95bfdf7bd270535cae37356333d"
LABELS = BASE / "labels.jsonl.gz"


def design():
    spec = read(BASE / "plan.json", PLAN)
    law = rb.design()
    require(
        spec["schema"] == "ton-response-refine-1"
        and spec["inputs"]
        == {
            "response": rb.SEAL,
            "orders": rb.TAPE_SHA,
            "states": law["inputs"]["curve_states"],
            "diagnostic": diagnostics.SEAL,
        }
        and spec["limits"]
        == {
            "states_per_rank": engine.STATES,
            "transitions_per_rank": engine.TRANSITIONS,
            "transitions_per_launch_per_mode": engine.LAUNCH,
            "brute_suffix": engine.BRUTE,
        }
        and spec["population"]
        and spec["pair_cost_nt"] == rb.COST
        and spec["stake_nt"] == TON
        and spec["miss_cost_nt"] == 0
        and spec["cap_bps"] == rb.CAP
        and spec["clock"] == [rb.DECISION, rb.ENTRY, rb.EXIT]
        and spec["execution_allowed"] is False,
        "Refinement law changed",
    )
    return spec


def validate(label, result):
    old = label["low_nt"], label["high_nt"]
    new = result["low_nt"], result["high_nt"]
    a, b = result["flow_low_nt"], result["flow_high_nt"]
    require(
        result["jetton"] == label["jetton"]
        and result["t0"] == label["t0"]
        and result["base_status"] == label["status"]
        and (result["base_low_nt"], result["base_high_nt"]) == old
        and result["ranks"] == label["ranks"]
        and 0 <= result["exact_ranks"] <= result["conflict_ranks"] <= result["ranks"]
        and result["exact_ranks"] + sum(result["failure_counts"].values()) == result["conflict_ranks"],
        "Evidence mapping changed",
    )
    if result["proof"] == "unchanged":
        require(old == new, "Altered baseline")
    elif result["proof"] == "tightened":
        require(
            result["exact_ranks"]
            and label["status"] == "bounded"
            and old != new
            and old[0] <= new[0] <= new[1] <= old[1],
            "Invalid tightening",
        )
    elif result["proof"] == "newly_bounded":
        require(
            result["exact_ranks"]
            and label["status"] == "unknown"
            and set(label["reason_counts"]).intersection(
                {"possible_graduation", "possible_exit_rounding", "infeasible_fixed_sale"}
            )
            and type(new[0]) is type(new[1]) is int
            and -(TON + rb.COST) < new[0] <= new[1],
            "Unsupported closure",
        )
    else:
        raise ValueError("Invalid refinement")
    require(new[0] is None or not label["misses"] or new[0] <= 0 <= new[1], "Certified miss disappeared")
    if result["flow_reason"] == "conditional_only":
        require(
            result["conflict_ranks"]
            and type(a) is type(b) is int
            and a <= b
            and (new[0] is None or new[0] <= a <= b <= new[1])
            and (not label["misses"] or a <= 0 <= b),
            "Conditional inventory mislabeled",
        )
    else:
        require(a is b is None, "Unvalidated ledger price")


def reconstruct(*, progress=False):
    from . import response_bounds_replay as base

    spec = design()
    tape = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    original = rb.rows()
    labels = base.sizes.load_rows(size_nanoton=TON)
    require(
        spec["inputs"]["states"] == base.c.TAPE_SHA
        and rb.design()["inputs"]["sizes_labels"] == base.sizes.LABELS_SHA,
        "Changed price inputs",
    )
    all_states = base.c.rows()
    previous = Counter()
    checks = Counter()
    results = []
    for n, (raw, s, reference, label) in enumerate(
        zip(tape.splitlines(), all_states, labels, original, strict=True), 1
    ):
        path = base.Path(json.loads(raw), s, reference)
        require(path.response(previous) == label, "Original rank response no longer reproduces")
        refined = engine.projection(path, label, checks)
        validate(label, refined)
        results.append(refined)
        if progress and n % 1000 == 0:
            print(n, Counter(r["proof"] for r in results), checks["primary_used"], flush=True)
    require(len(results) == rb.N, "Missing refinements")
    checks.update({"source_" + k: v for k, v in previous.items()})
    return results, dict(checks)


def manifest():
    design()
    require(SEAL, "Unsealed refinement")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["n"] == rb.N
        and card["execution_allowed"] is False
        and card["response"] == rb.SEAL,
        "Changed refinement release",
    )
    return card


def report():
    return read(BASE / "report.json", manifest()["report"])


def rows():
    raw = rb.unpack(LABELS, manifest()["labels"])
    results = [json.loads(line) for line in raw.splitlines()]
    for base, new in zip(rb.rows(), results, strict=True):
        validate(base, new)
    return results


def verify(*, sources=False):
    from . import response_refine_stats as stats

    doc = report()
    results = rows()
    if sources:
        actual, checks = reconstruct()
        require(results == actual and doc["checks"] == checks, "Recomputed supports differ")
    require(stats.summary(results, doc["checks"]) == doc, "Historical precision changed")
    return doc


def publish(*, projected=None):
    from . import response_refine_stats as stats

    require(not SEAL and not (BASE / "seal.json").exists(), "Already frozen")
    results, checks = projected if projected is not None else reconstruct(progress=True)
    doc = stats.summary(results, checks)
    raw = rb.raw_labels(results)
    require(len(raw) <= rb.LIMIT, "Oversized overlay")
    put(LABELS, gzip.compress(raw, compresslevel=5, mtime=0))
    save(BASE / "report.json", doc)
    card = {
        "plan": PLAN,
        "response": rb.SEAL,
        "n": len(results),
        "report": digest(BASE / "report.json"),
        "labels": sha256(raw).hexdigest(),
        "execution_allowed": False,
    }
    save(BASE / "seal.json", card)
    print(digest(BASE / "seal.json"))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", action="store_true", help="Recompute all reserve states from the local order tape"
    )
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
