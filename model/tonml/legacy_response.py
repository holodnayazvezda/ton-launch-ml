"""Audit fixed curve projections on three historical TON factories. No training or execution."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from . import legacy_data as old
from . import scenario_curve as curve
from .core import HOME, ROOT, TON, digest, encode, put, read, require, utc
from .entry_audit import threshold
from .mark_plan import COST
from .pilot_execution_replay import transact

BASE = HOME / "legacy_response"
PLAN = "e3943b2014573a054dafee7e25f6fc9ce2d2195bd2f382da4abbf24ad9abea3d"
FOLLOWUP = "8a0e18f00c11dd73fa5b23ede3ac7a433dd0e49a24f2357b343bbba55918a39f"
ENTRY = 65
EXIT = 245
CAP = 500
POLICIES = ("whole", "observed_pre_entry", "index_whole", "index_observed_pre_entry")
RELAXED = ("partner_schedule", "referrer", "fee_formula")


def design():
    doc = read(BASE / "plan.json", PLAN)
    extra = read(BASE / "followup.json", FOLLOWUP)
    require(
        doc["legacy_plan"] == old.PLAN
        and doc["indexes"] == old.INDEXES
        and doc["inputs"] == {v: old.index(v)["inputs_sha256"] for v in old.VERSIONS}
        and doc["dates"] == ["2025-01-01", old.plan()["end_exclusive"]]
        and doc["versions"] == list(old.VERSIONS)
        and doc["age"] == [60, ENTRY, EXIT]
        and doc["maturity"] == 1800
        and doc["stake"] == TON
        and doc["cost"] == COST
        and doc["limit_bps"] == CAP
        and doc["levels"] == [20]
        and extra["parent"] == PLAN
        and doc["execution_allowed"] is doc["training_allowed"] is extra["training_allowed"] is False,
        "Unsupported audit",
    )
    return doc


@dataclass(frozen=True, slots=True)
class Call:
    age: int
    lt: int
    buy: bool
    amount: int
    minimum: int
    partner: int | None
    owner: str | None
    observed: int | None
    issue: str | None
    state: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Result:
    reason: str
    net: int | None
    cap: str


def validate_path(state, calls):
    require(
        state["source"] in old.VERSIONS and state["split"] == "training_only",
        "Only archived older factories are allowed",
    )
    require(
        calls
        and calls[0].age == 0
        and calls[0].lt > 0
        and calls[-1].age <= EXIT
        and all(a.lt < b.lt and a.age <= b.age for a, b in zip(calls, calls[1:])),
        "Missing genesis, unordered or late master requests",
    )
    for age in (60, ENTRY, EXIT):
        seen = next((c.state for c in reversed(calls) if c.age < age), (0, 0))
        require(seen == (state[f"s{age}"], state[f"r{age}"]), "Changed archived reserves")


def scenario(signal, calls, policy):
    """Fixed order flow, excluding ties. Never infer a future rate from a realized transfer."""
    require(policy in POLICIES and curve.eligible(signal, TON), "Invalid diagnostic population")
    p = signal["parameters"]
    cap = "unknown"
    tolerate = policy.startswith("index_")
    for r in calls:
        if r.age >= ENTRY:
            break
        if r.issue and not (
            (policy.endswith("observed_pre_entry") and r.issue in RELAXED and r.observed is not None)
            or (tolerate and r.issue == "absent_data_hash")
        ):
            return Result("pre_" + r.issue, None, cap)
    if any(c.age == ENTRY for c in calls):
        return Result("entry_tie", None, cap)
    before = signal["s65"], signal["r65"]
    units, current = transact(p, before, True, TON)
    if units is None:
        return Result("entry_branch", None, cap)
    require(units == curve._buy(p, *before, TON)[0], "Different entry arithmetic")
    cap = "admit" if units >= threshold(signal, CAP) else "miss"
    reduced = set()
    for r in calls:
        if r.age < ENTRY:
            continue
        if r.age == EXIT:
            return Result("exit_tie", None, cap)
        if r.issue and not (tolerate and r.issue == "absent_data_hash"):
            return Result("post_" + r.issue, None, cap)
        require(
            r.owner and r.amount > 0 and r.minimum >= 0 and r.partner in (0, 60),
            "Incomplete supported intervening request",
        )
        if not r.buy and r.owner in reduced:
            return Result("seller_dependency", None, cap)
        out, after = transact(p, current, r.buy, r.amount, r.partner)
        if out is None or after[0] < units:
            return Result("intervening_branch", None, cap)
        if (out >= r.minimum) != (r.observed is not None):
            return Result("different_fill", None, cap)
        if r.observed is not None:
            current = after
            if r.buy and out < r.observed:
                reduced.add(r.owner)
    proceeds, _ = transact(p, current, False, units)
    if proceeds is None:
        return Result("exit_branch", None, cap)
    require(proceeds == curve._sell(p, *current, units)[0], "Different exit arithmetic")
    return Result("curve_only", proceeds - TON - COST, cap)


def hit(net):
    return int(net is not None and 5 * net >= TON)


def record(result, static, base_cap):
    known = result.net is not None
    require(
        result.cap in ("admit", "miss", "unknown")
        and (not known or result.cap != "unknown")
        and (result.cap == "unknown" or (result.cap == "admit") == base_cap),
        "Different quote cap",
    )
    cap_known = result.cap == "miss" or known
    return dict(
        reason=result.reason,
        curve_candidate=int(known),
        cap_admission=result.cap,
        candidate_gain20=hit(result.net),
        matched_static_gain20=int(known and hit(static)),
        unresolved_static_gain20=int(not known and hit(static)),
        switched_to_gain20=int(known and not hit(static) and hit(result.net)),
        switched_from_gain20=int(known and hit(static) and not hit(result.net)),
        cap_candidate=int(cap_known),
        cap_candidate_gain20=int(result.cap == "admit" and hit(result.net)),
        cap_matched_static_gain20=int(cap_known and base_cap and hit(static)),
        cap_unknown=int(not cap_known),
    )


def summarize(rows):
    coverage = Counter()
    policies = {}
    for r in rows:
        coverage.update(r["coverage"])
    for policy in POLICIES:
        reasons = Counter()
        positives = Counter()
        caps = Counter()
        counts = Counter()
        for row in rows:
            if "projections" not in row:
                continue
            p = row["projections"][policy]
            reasons[p["reason"]] += 1
            if row["coverage"]["static_gain20"]:
                positives[p["reason"]] += 1
            caps[p["cap_admission"]] += 1
            counts.update({k: v for k, v in p.items() if type(v) is int})
        require(
            sum(reasons.values())
            == sum(caps.values())
            == coverage["eligible"]
            == counts["cap_candidate"] + counts["cap_unknown"]
            and counts["curve_candidate"] == reasons["curve_only"]
            and sum(positives.values()) == coverage["static_gain20"]
            and counts["matched_static_gain20"] + counts["unresolved_static_gain20"]
            == coverage["static_gain20"]
            and counts["matched_static_gain20"]
            + counts["switched_to_gain20"]
            - counts["switched_from_gain20"]
            == counts["candidate_gain20"],
            "Incomplete response ledger",
        )
        policies[policy] = dict(
            reasons=dict(reasons), static_gain20_reasons=dict(positives), caps=dict(caps), **counts
        )
    require(
        policies["whole"]["curve_candidate"] <= policies["observed_pre_entry"]["curve_candidate"],
        "Unexpected sensitivity population",
    )
    return dict(coverage=dict(coverage), policies=policies)


def mature(rows, day):
    start = utc(day)
    eligible = [r for r in rows if r["coverage"]["eligible"] and r["t0"] + 1800 <= start]
    return dict(
        eligible=len(eligible),
        static_gain20=sum(r["coverage"]["static_gain20"] for r in eligible),
        whole={
            k: sum(r["projections"]["whole"][k] for r in eligible)
            for k in ("curve_candidate", "candidate_gain20", "cap_candidate", "cap_candidate_gain20")
        },
    )


def sources():
    files = [
        "tonml/" + n + ".py"
        for n in "legacy_data legacy_market legacy_source legacy_response legacy_response_source scenario_curve pilot_execution_replay entry_audit price core mark_plan".split()
    ]
    files.extend(
        ["ton_ml_indexed.py", "ton_uranus_trade.py", "ton_uranus_curve.py", "ton_uranus_replay.py"]
    )
    return {f: digest(ROOT / f) for f in files}


def report():
    from . import legacy_response_source as src

    spec = design()
    rows = []
    cohorts = {}
    for v in old.VERSIONS:
        subset, meta = src.scan(v)
        cohorts[v] = dict(**summarize(subset), audit=meta)
        rows.extend(subset)
        print(v, len(subset), "records checked", flush=True)
    stats = summarize(rows)
    require(
        len(rows) == len(set(r["jetton"] for r in rows)) == spec["n"]
        and stats["coverage"]["eligible"] == spec["eligible"],
        "Different population",
    )
    return dict(
        plan=PLAN,
        followup=FOLLOWUP,
        code=sources(),
        cohorts=cohorts,
        all=stats,
        mature_by_utc={
            day: mature(rows, day) for day in read(BASE / "followup.json", FOLLOWUP)["cutoffs"]
        },
        verified_contract_responses=0,
        diagnostic_sha256=sha256(b"".join(encode(r) for r in rows)).hexdigest(),
        description="Conditional curve projections, not verified historical contracts, execution or new independent launches.",
        training_allowed=False,
        execution_allowed=False,
        offline_only=True,
    )


def publish(*, build=False):
    doc = report()
    file = BASE / "report.json"
    raw = encode(doc, pretty=True)
    require(file.resolve() == file and not file.is_symlink(), "Unsafe audit destination")
    if build and not file.exists():
        put(file, raw)
    require(file.read_bytes() == raw, "Different historical audit")
    print("Audit SHA-256", digest(file))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", action="store_true")
    publish(build=cli.parse_args().build)
