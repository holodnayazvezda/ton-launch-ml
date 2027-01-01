"""Separate sensitivity of the original forecast streams to conditional payout settlement."""

from __future__ import annotations

import argparse
from collections import Counter

from . import payout_grid as alternate
from . import return_dist_grid_cost as cost
from . import return_dist_grid_execution as dx
from . import return_dist_grid_execution_stats as cash
from .core import HOME, TON, digest, encode, read, require, save

BASE = HOME / "return_dist_grid_payout"
PLAN = "7245377ae56e0b73c02ba88139fe1cd0a4f17707e7bc28efc97620f92870ffce"
SEAL = "73ac8c355baa6eda3bb379738b15902b020cd803bf358aae458604afe6d99cfb"
PHASES = ("before_decision", "before_entry", "after_entry")


def design():
    alternate.release()
    return cost.design(root=BASE, pin=PLAN, payout=alternate.SEAL)


def phase(claims):
    """Last affected claim. Any post-entry claim places the launch on the conditional side."""
    require(
        claims and all(type(p["age"]) is int and 0 <= p["age"] < 245 for p in claims),
        "Invalid payout clock",
    )
    age = max(x["age"] for x in claims)
    return "after_entry" if age > 65 else "before_entry" if age >= 60 else "before_decision"


def labels():
    allowed = alternate.chosen()
    for i, ((a, t, old), (master, utc, new)) in enumerate(
        zip(dx.refined.rows(), alternate.rows(), strict=True)
    ):
        require((master, utc) == (a, t), "Settlement clock or key changed")
        row = allowed.pop(i, None)
        tag = None if row is None else phase(row["claims"])
        if tag is None:
            require(old == new, "Unexpected settlement outside the verified sample")
        else:
            alternate.engine.validate(old, new, later=tag == "after_entry")
        yield a, t, new, old, tag
    require(not allowed, "Extra settlement row")


def newly(selected):
    """Only outcomes that were originally open can become numerical in this sensitivity."""
    facts = [x for x in selected if x.row.original.status == "unknown"]
    opened = [x for x in facts if x.row.refined.status == "unknown"]
    changes = {}
    for tag in PHASES:
        group = [x.row.refined for x in facts if x.phase == tag and x.row.refined.status != "unknown"]
        if tag == "after_entry":
            require(
                all(q.status != "strict" for q in group),
                "A later payout cannot become a strict execution",
            )
        counts = Counter(q.status for q in group)
        changes[tag] = dict(
            n=len(group),
            status={s: counts[s] for s in ("miss", "strict", "bounded")},
            net_nt=[sum(q.low for q in group), sum(q.high for q in group)],
        )
    require(sum(v["n"] for v in changes.values()) + len(opened) == len(facts), "Unattributed settlement")
    return dict(previously_open=len(facts), remaining_open=len(opened), additional=changes)


def conditional(obj):
    """Expose the conditional outcome under its own name, without changing prior results."""
    if isinstance(obj, dict):
        require("conditional" not in obj, "Ambiguous output keys")
        return {"conditional" if k == "refined" else k: conditional(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [conditional(x) for x in obj]
    return obj


def evaluate(rows, k, reference):
    result = {"all_eligible": newly(rows)}
    actual = [row.row for row in rows]
    by_method = {}
    for method in dx.METHODS:
        selected = [x for x in rows if getattr(x.row.r, method)[k] > 0]
        trial = [x.row for x in selected]
        by_method[method] = trial
        target = {}
        for slot in dx.CAPACITY:
            one = slot == "one"
            subset = cash.admit(selected, one)
            compared = cash.stream(trial, k, method, one)
            before = reference[method][slot]
            require(
                compared.pop("original") == before["refined"]
                and all(
                    compared[field] == before[field]
                    for field in ("n", "nominal", "predicted_nt", "skipped")
                )
                and all(
                    compared["periods"][p]["nominal"] == before["periods"][p]["nominal"]
                    for p in cost.WINDOWS
                ),
                "Original stream or pricing terms changed",
            )
            compared["changes"] = newly(subset)
            require(
                compared["changes"]["remaining_open"] == compared["refined"]["base"]["open_n"],
                "Changed settlement population",
            )
            target[slot] = conditional(compared)
        target["all_zero_error"] = cash.errors(actual, k, method, "refined")
        result[method] = target
    result["paired"] = {}
    for slot in dx.CAPACITY:
        pair = cash.paired(
            cash.admit(by_method["half"], slot == "one"),
            cash.admit(by_method["donor"], slot == "one"),
            dx.TAG[k][0],
        )
        earlier = reference["paired"][slot]
        require(
            pair["common"] == earlier["common"]
            and pair["nominal_delta_nt"] == earlier["nominal_delta_nt"]
            and all(pair[key]["n"] == earlier[key]["n"] for key in ("added", "removed")),
            "Different paired selection",
        )
        result["paired"][slot] = conditional(pair)
    return result


def compute():
    design()
    old = dx.report()["by"]
    sample = cost.trial_grid(labels())
    by = {}
    mechanical = {}
    for k, ((size, cap), rows) in enumerate(zip(dx.TAG, sample, strict=True)):
        key = f"{size}_{cap}"
        by[key] = evaluate(rows, k, old[key])
        mechanical[key] = cost.evaluate(rows, k, old[key])
    return dict(
        plan=PLAN,
        rows=dx.N,
        cells=dx.CELLS,
        by=by,
        mechanical=mechanical,
        counts=cost.conclusion(mechanical),
        execution_allowed=False,
        conditional_payout=True,
    )


def publish():
    require(not SEAL and not (BASE / "seal.json").exists(), "Already frozen")
    doc = compute()
    save(BASE / "report.json", doc)
    card = dict(
        plan=PLAN, report=digest(BASE / "report.json"), conditional_payout=True, execution_allowed=False
    )
    save(BASE / "seal.json", card)
    print("SHA-256", digest(BASE / "seal.json"))
    return doc


def report():
    design()
    require(SEAL, "No settlement sensitivity report")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["execution_allowed"] is False
        and card["conditional_payout"] is True,
        "Unmatched payout comparison",
    )
    return read(BASE / "report.json", card["report"])


def verify():
    doc = report()
    require(compute() == doc, "Payout sensitivity changed")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--method", choices=dx.METHODS, default="half")
    parser.add_argument("--slots", choices=dx.CAPACITY, default="one")
    args = parser.parse_args()
    doc = verify() if args.verify else report()
    if args.json:
        print(encode(doc).decode(), end="")
        return
    print("Только чувствительность к допущению о выплатах. Факт получения TON не проверен.")
    print("  TON  Лимит Решений  Открыто до и после       Диапазон по конечным, TON")
    for size, cap in dx.TAG:
        q = doc["by"][f"{size}_{cap}"][args.method][args.slots]
        d = q["changes"]
        low, high = q["conditional"]["base"]["closed_nt"]
        print(
            f"{size / TON:5g}  {cap / 100:4g}% {q['n']:7d} {d['previously_open']:10d} → {d['remaining_open']:5d}   "
            f"[{low / TON:10.3f}, {high / TON:10.3f}]"
        )


if __name__ == "__main__":
    main()
