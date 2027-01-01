"""Historical delivery-delay stress test of the two frozen +30 portfolios."""

from __future__ import annotations

import argparse
import gzip
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
from types import FunctionType

from . import lab_early_audit as oracle
from . import lab_early_clock as clock
from . import lab_early_signed_audit as audit
from .core import END, HOME, digest, encode, iso, read, require

BASE = HOME / "lab_early_delay"
PLAN = "7f85d4261f0d5df7ea2e959271a6d8a5154e256e5a93e8bd556190a8790639a3"
CONTROL = "baseline"
ARMS = {"signed_history_gt_0.5": "history_signed", "primary_market": "market_growth"}
MODES = (clock.ORDINARY, clock.PAYOUT)
AUDIT_SEAL = "data/ton_ml/lab_early_signed_audit/seal.json"
portable = clock.ep.portable


def design():
    plan = read(BASE / "plan.json", PLAN)
    require(
        not plan["execution_allowed"]
        and all(digest(src) == pin for src, pin in plan["sources"].items()),
        "Changed delay study sources",
    )
    times = {
        CONTROL: tuple(plan[CONTROL]),
        **{key: tuple(value) for key, value in plan["primary_entry_only"].items()},
        **{key: tuple(value) for key, value in plan["secondary_matched_delay"].items()},
    }
    require(
        times[CONTROL] == clock.EARLY
        and all(t[0] == 30 and t[2] == 90 and t[-1] < clock.rb.EXIT for t in times.values())
        and all(tuple(sorted(set(t))) == t for t in times.values()),
        "Changed delivery schedules",
    )
    clock_proof = read(clock.BASE / "seal.json")
    require(
        digest(oracle.__file__) == read(clock.BASE / "report.json", clock_proof["report"])["audit_sha256"],
        "Changed independent oracle",
    )
    return plan, times


def age_mapper(times, tail_start):
    """Keep the cut ranks and the first missing-call boundary with a single age map."""

    def move(age):
        require(type(age) is int and 0 <= age <= times[-1], "Event outside physical clock")
        i = bisect_left(times, age)
        if age == times[i]:
            return clock.ORIGINAL[i]
        if i == 0 or times == clock.EARLY:
            return age + clock.OFFSET
        # No solver query falls inside a bin. Use two slots to keep the known
        # prefix strictly earlier than the first missing call in that bin.
        return clock.ORIGINAL[i - 1] + (2 if tail_start is not None and age >= tail_start else 1)

    return move


def checked_path(source, signal, times, to_age):
    records = [[to_age(c.age), *c[1:8]] for c in source.calls if c.age <= times[-1]]
    tail = [to_age(age) for age in source.tail if age <= times[-1]]
    path = clock.af.FreshPath(
        (signal["jetton"], records, tail, source.failure if tail else None), signal
    )
    require(
        len(path.ages) == bisect_right(source.ages, times[-1])
        and path.states == source.states[: len(path.calls) + 1]
        and [row[1:] for row in path.calls] == [row[1:] for row in source.calls[: len(path.calls)]]
        and all(
            (bisect_left(path.ages, nominal), bisect_right(path.ages, nominal))
            == (bisect_left(source.ages, physical), bisect_right(source.ages, physical))
            for physical, nominal in zip(times, clock.ORIGINAL, strict=True)
        ),
        "Reclocking changed a transaction, state, or same-second rank",
    )
    return path


def context(path, clean, minute, times):
    s, r, graduated = clock.before(minute["events"], times[0])
    x, y, finished = clock.before(minute["events"], times[1])
    full = clean or path
    i = bisect_left(full.ages, times[-1])
    sr = full.states[i] if i < len(full.states) else (None, None)
    reason = None
    if finished:
        reason = "migration_before_entry"
    elif clock.cv._reserved(path.p, x, y):
        reason = "reserved_region_before_entry"
    return {
        "parameters": path.p,
        "jetton": minute["jetton"],
        "t0": minute["t0"],
        "s60": s,
        "r60": r,
        "graduated_60s": int(graduated),
        "s65": x,
        "r65": y,
        "s245": sr[0],
        "r245": sr[1],
        "reason_before": reason,
    }


def settlement(clean, row, active, original_claims, times, to_age):
    surviving = [q for q in original_claims if q["age"] <= times[-1]]
    if not original_claims:
        return None, None, surviving, "no_verified_source"
    if not surviving:
        return None, None, surviving, "after_expiry"
    if not active.eligible:
        return None, None, surviving, "ineligible"
    if any(q["age"] in (times[1], times[-1]) for q in surviving):
        return None, None, surviving, "entry_or_late_payment_tie"
    shifted = checked_path(clean, active.signal, times, to_age)
    payments = {
        "observed_only": True,
        "reason": None,
        "static_partner_bps": row["static_partner_bps"],
        "records": [list(x[:8]) for x in shifted.calls],
        "outputs": [shifted.quantity(i) for i in shifted.indices(clock.rb.ENTRY)],
        "claims": [{**q, "age": to_age(q["age"])} for q in surviving],
    }
    # The engine rechecks the combined chronology, transaction identities,
    # clean and ordinary rank parity, and origin of the updated entry quantities.
    portable.evidence(active, shifted, payments)
    return shifted, payments, surviving, "checked"


def physical_oracle(times):
    """Use isolated original oracle functions with cutpoints on untouched physical ages."""
    names = ("DECISION", "ENTRY", "TRIGGER", "EARLY", "LATE")
    scope = {**vars(oracle), **dict(zip(names, times, strict=True))}
    for function in (oracle.walk, oracle.compare, oracle.check):
        scope[function.__name__] = FunctionType(function.__code__, scope)
    return scope["check"]


def evaluate(path, clean, row, original_claims, minute, times, verify):
    signal = context(path, clean, minute, times)
    to_age = age_mapper(times, path.tail[0] if path.tail else None)
    active = checked_path(path, signal, times, to_age)
    settled, payments, surviving, evidence_status = settlement(
        clean, row, active, original_claims, times, to_age
    )
    pair = portable.one(active, settled, payments)
    require(
        all(
            q.outcome.allowed and q.early.min_out == q.late.min_out == active.limit
            and q.early.visible == q.late.visible == active.visible
            for q in pair
        ),
        "Held forecast lost its original decision quote",
    )
    ordinary_counts, conditional_counts = Counter(), Counter()
    verify(path, (), pair.ordinary.outcome, ordinary_counts)
    if settled is not None:
        verify(clean, surviving, pair.conditional.outcome, conditional_counts)
    else:
        require(pair.ordinary == pair.conditional, "Unsupported alternative payout")
    ties = {
        str(t): bisect_right(path.ages, t) - bisect_left(path.ages, t)
        for t in times
    }
    return pair, evidence_status, ties, signal["reason_before"], ordinary_counts, conditional_counts


def roster(plan):
    proof = read(audit.BASE / "seal.json", plan["sources"][AUDIT_SEAL])
    spec = read(audit.BASE / "plan.json", proof["plan"])
    published = read(audit.BASE / "report.json", proof["report"])
    require(
        digest(audit.__file__) == proof["code"]
        and not (proof["execution_allowed"] or spec["execution_allowed"] or published["execution_allowed"]),
        "Changed attempt audit",
    )
    rows, expected, _ = audit._read(spec)
    selected = {}
    for tag, name in ARMS.items():
        arm, _, policy, _ = audit.MODES[name]
        selected[tag] = audit._flow(rows, expected[arm][policy], name)["all"]
        require(len(selected[tag]) == plan["arms"][tag], "Wrong number of fixed attempts")
    benchmarks = {tag: published["windows"]["all"]["arms"][name] for tag, name in ARMS.items()}
    return selected, benchmarks, spec["pins"]["clock"]


def replay(selected, labels, times):
    requested = {launch.key: launch for ordered in selected.values() for launch in ordered}
    checked = {item["key"]: item for item in clock.load(expected=labels) if item["key"] in requested}
    require(requested.keys() == checked.keys(), "Missing selected original schedule")
    oracle_by_clock = {name: physical_oracle(t) for name, t in times.items()}
    tape, validation = {}, {name: {mode: Counter() for mode in MODES} for name in times}
    for minute, signal, raw_tape, row, old, paid, period, creator in clock.jobs():
        key = old.key
        if key not in requested:
            continue
        launch = requested[key]
        require(
            key not in tape
            and key == paid.key == sha256(signal["jetton"].upper().encode()).hexdigest()
            and minute["jetton"] == signal["jetton"] and minute["parameters"] == signal["parameters"]
            and launch.t0 == signal["t0"] == minute["t0"] == old.t0 == paid.t0
            and launch.t0 + END < audit.PROTECTED
            and (creator, period) == (launch.creator, launch.period)
            and clock.before(minute["events"], 60)
            == (signal["s60"], signal["r60"], bool(signal["graduated_60s"])),
            "Wrong historical source identity, state or chronology",
        )
        path = clock.af.FreshPath(json.loads(raw_tape), signal)
        clean = clock.af.FreshPath((minute["jetton"], row["records"], [], None), signal) if row is not None else None
        original_claims = portable.evidence(path, clean, row) if clean is not None else ()
        source = portable.one(path, clean, row)
        require(
            source.ordinary == old[2:] and source.conditional == paid[2:],
            "Reference +60 changed",
        )
        published = portable.Pair(*(clock.trial(checked[key], 30, mode) for mode in MODES))
        recomputed, used = clock.translate(path, clean, row, minute, Counter())
        require(
            recomputed == published and used == checked[key]["payments_used"],
            "Published +30 control did not fully replay",
        )
        scenarios = {}
        for name, t in times.items():
            pair, evidence, ties, reason, ordinary_stats, conditional_stats = evaluate(
                path, clean, row, original_claims, minute, t, oracle_by_clock[name]
            )
            if name == CONTROL:
                require(pair == published and (evidence == "checked") == used, "Adapter +35 mismatch")
            require(
                all(trial.early[1:4] == base.early[1:4] and trial.late[1:4] == base.late[1:4]
                    for trial, base in zip(pair, published, strict=True)),
                "The physical delay changed the frozen decision quote, visibility or blockage",
            )
            validation[name][clock.ORDINARY].update(ordinary_stats)
            validation[name][clock.PAYOUT].update(conditional_stats)
            scenarios[name] = {"pair": pair, "settlement": evidence, "ties": ties, "reason_before": reason}
        tape[key] = scenarios
    require(requested.keys() == tape.keys(), "Missing selected tape coverage")
    return tape, validation


def conflicts(selected, times):
    prior_end = -1
    decision, entry = [], []
    for launch in selected:
        if launch.t0 + times[0] <= prior_end:
            decision.append(launch.key)
        if launch.t0 + times[1] <= prior_end:
            entry.append(launch.key)
        prior_end = launch.t0 + times[-1]
    return {"decision_count": len(decision), "entry_count": len(entry), "decision_keys": decision, "entry_keys": entry}


def comparative_stats(outcomes, reference):
    result = audit._money(outcomes)
    old = audit._money(reference)
    closed = [(new, base) for new, base in zip(outcomes, reference, strict=True)
              if new.low is not None and base.low is not None]
    result["change_stress_lower_nt"] = result["stress_lower_nt"] - old["stress_lower_nt"]
    result["common_closed"] = len(closed)
    result["common_closed_lower_net_change_nt"] = sum(new.low - base.low for new, base in closed)
    result["rank_totals"] = {
        "entry_alternatives": sum(q.entries for q in outcomes),
        "rejected_entry_alternatives": sum(q.misses for q in outcomes),
    }
    result["trigger"] = dict(Counter(q.trigger for q in outcomes))
    result["row_changes"] = dict(
        Counter(f"{base.status}->{new.status}" for new, base in zip(outcomes, reference, strict=True))
    )
    return result


def summary(selected, tape, benchmarks, times):
    report = {}
    for arm, launches in selected.items():
        def projected(keys, name, mode):
            return [getattr(tape[x.key][name]["pair"], mode).outcome for x in keys]

        strict_times = (*times[CONTROL][:-1], END)
        launch_rows = tuple(launches)
        report[arm] = {
            "attempts": len(launch_rows),
            "strict_1025_fixed_reservation": conflicts(launch_rows, strict_times),
            "scenarios": {},
        }
        omit = max(launch_rows, key=lambda x: (audit.early._value(x.conditional), x.key))
        without = tuple(x for x in launch_rows if x.key != omit.key)
        dec = tuple(x for x in launch_rows if x.period.startswith("dec"))
        report[arm]["excluded_best_baseline_key"] = omit.key
        for name, physical in times.items():
            contexts = [tape[x.key][name] for x in launch_rows]
            scenario = {
                "physical_clock": physical,
                "fixed_slot_overlaps": conflicts(launch_rows, physical),
                "structural_entry_reasons": dict(Counter(row["reason_before"] for row in contexts if row["reason_before"])),
                "settlement": dict(Counter(row["settlement"] for row in contexts)),
                "same_second_tie_launches": {
                    str(t): sum(row["ties"][str(t)] > 0 for row in contexts) for t in physical
                },
            }
            for mode in MODES:
                ref = projected(launch_rows, CONTROL, mode)
                if name == CONTROL:
                    require(audit._money(ref) == benchmarks[arm][mode], "Original published wallet cash changed")
                outcome = projected(launch_rows, name, mode)
                scenario[mode] = comparative_stats(outcome, ref)
                scenario[mode]["without_best_baseline"] = comparative_stats(
                    projected(without, name, mode), projected(without, CONTROL, mode)
                )
                scenario[mode]["december"] = comparative_stats(projected(dec, name, mode), projected(dec, CONTROL, mode))
            report[arm]["scenarios"][name] = scenario
    return report


def deliver(*, build=False):
    plan, times = design()
    selected, benchmarks, labels = roster(plan)
    tape, validation = replay(selected, labels, times)
    scenario_stats = summary(selected, tape, benchmarks, times)
    arm_keys = {name: {x.key for x in rows} for name, rows in selected.items()}
    launches = {x.key: x for rows in selected.values() for x in rows}
    payload = b"".join(
        encode({
            "key": key,
            "t0": item.t0,
            "period": item.period,
            "arms": [name for name, keys in arm_keys.items() if key in keys],
            "scenarios": tape[key],
        })
        for key, item in sorted(launches.items())
    )
    report = {
        "plan": PLAN,
        "execution_allowed": False,
        "historical_only": True,
        "research_only": True,
        "scenario_stats": scenario_stats,
        "distinct_launches": len(tape),
        "last_maturity_utc": iso(max(x.t0 for rows in selected.values() for x in rows) + END),
        "reference_full_trial_parity": len(tape),
        "independent_oracle": validation,
        "rows": sha256(payload).hexdigest(),
    }
    body = encode(report, pretty=True)
    compressed = gzip.compress(payload, mtime=0)
    seal = {
        "plan": PLAN,
        "report": sha256(body).hexdigest(),
        "rows": report["rows"],
        "code": digest(__file__),
        "execution_allowed": False,
        "historical_only": True,
    }
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
        from ton_ml_window import save

        save(BASE / "report.json", body)
        save(BASE / "rows.jsonl.gz", compressed)
        save(BASE / "seal.json", encode(seal, pretty=True))
    require(read(BASE / "seal.json") == seal and (BASE / "report.json").read_bytes() == body
            and (BASE / "rows.jsonl.gz").read_bytes() == compressed, "Different replay bytes")
    print("seal", digest(BASE / "seal.json"))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("build", "verify"):
        mode.add_argument("--" + action, action="store_true")
    args = cli.parse_args()
    deliver(build=args.build)
