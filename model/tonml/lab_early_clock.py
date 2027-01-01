"""Replay TON launches with a 30-second prefix and a simulated entry at +35 s.

All columns in this module are for outcome production. They must never be model inputs.
Only model-independent archives of the R1 study are admissible.
"""

from __future__ import annotations

import argparse
import gzip
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context

from . import earliness_data as src
from . import exit_trigger_payout as ep
from . import lab_issuer_trainweight as owners
from . import participants
from . import rb_fresh_engine as af
from . import rolling_data as rd
from . import scenario_curve as cv
from .core import END, HOME, TON, digest, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_early_clock"
PLAN = "88cc52513fc75061152e57d253c0767c94669c8793c090174361c2462e9025b5"
EARLY = (30, 35, 90, 95, 215)
ORIGINAL = (60, 65, 120, 125, 245)
OFFSET = ORIGINAL[0] - EARLY[0]
ORDINARY = "ordinary"
PAYOUT = "conditional"
N = 14329
N_TEST = 9895
MAX_BYTES = 35_000_000
EARLY_AUDIT = "c7f55f1d92e48ee9cef170889bd00c4141c4ad84f322b13de97a63c5eb200f0b"
rb = ep.g.rb


def design():
    spec = read(BASE / "plan.json", PLAN)
    ep.design()
    modules = (ep, ep.portable, ep.e, af, cv, src, rd, ep.portable.clock, ep.payments, ep.ordinary)
    require(
        spec["solver"] == {m.__name__: digest(m.__file__) for m in modules}
        and spec["sources"]
        == {
            "minute": src.SEAL,
            "responses": rb.TAPE_SHA,
            "states": cv.TAPE_SHA,
            "payments": ep.payments.m.SEAL,
            "conditional": ep.SEAL,
            "original": ep.ordinary.SEAL,
        }
        and spec["clocks"] == [list(EARLY), list(ORIGINAL)]
        and ORIGINAL == (rb.DECISION, rb.ENTRY, ep.e.TRIGGER, ep.e.EARLY, ep.e.LATE)
        and tuple(k + OFFSET for k in EARLY) == ORIGINAL
        and spec["stake"] == TON
        and spec["wait"] == END
        and spec["cost"] == rb.COST
        and spec["early_cap_bps"] == rb.CAP == 500
        and not spec["execution_allowed"]
        and spec["historical_only"],
        "Changed schedule study",
    )
    return spec


def before(events, second):
    """Last executed state strictly before the observation, never including a same-age fill."""
    state = (0, 0, False)
    for e in events:
        if e[0] >= second:
            break
        state = (e[6], e[7], e[8])
    return state


def shifted(path, signal):
    calls = [[x.age + OFFSET, *x[1:8]] for x in path.calls if x.age <= EARLY[-1]]
    tail = [a + OFFSET for a in path.tail if a <= EARLY[-1]]
    return af.FreshPath((signal["jetton"], calls, tail, path.failure if tail else None), signal)


def new_context(path, clean, minute):
    """Build the shifted engine registers from observations on the original timeline."""
    s, r, done = before(minute["events"], EARLY[0])
    x, y, end = before(minute["events"], EARLY[1])
    full = clean or path
    i = bisect_left(full.ages, EARLY[-1])
    sr = full.states[i] if i < len(full.states) else (None, None)
    reason = (
        "migration_before_entry"
        if end
        else ("reserved_region_before_entry" if cv._reserved(path.p, x, y) else None)
    )
    return {
        "parameters": path.p,
        "jetton": minute["jetton"],
        "t0": minute["t0"],
        "s60": s,
        "r60": r,
        "graduated_60s": int(done),
        "s65": x,
        "r65": y,
        "s245": sr[0],
        "r245": sr[1],
        "reason_before": reason,
    }


def settlement(path, clean, row, active, checks):
    """Revalidate all upstream payment evidence before censoring at the new expiry."""
    if clean is None:
        require(row is None, "Unmatched clean path")
        return None, None
    claims = ep.portable.evidence(path, clean, row)
    surviving = [q for q in claims if q["age"] <= EARLY[-1]]
    if not surviving:
        checks["payments_after_exit_only"] += 1
        return None, None
    if not active.eligible:
        checks["payments_ineligible"] += 1
        return None, None
    if any(q["age"] in (EARLY[1], EARLY[-1]) for q in surviving):
        checks["tied_payment_preserved"] += 1
        return None, None
    adjusted = shifted(clean, active.signal)
    verified = {
        "observed_only": True,
        "reason": None,
        "static_partner_bps": row["static_partner_bps"],
        "records": [list(x[:8]) for x in adjusted.calls],
        "outputs": [adjusted.quantity(i) for i in adjusted.indices(rb.ENTRY)],
        "claims": [{**q, "age": q["age"] + OFFSET} for q in surviving],
    }
    # The unshifted records and changed proof still have exactly the same ordered calls.
    require(
        [list(x[1:8]) for x in adjusted.calls]
        == [list(x[1:8]) for x in row["records"] if x[0] <= EARLY[-1]],
        "Lost a verified request during the clock translation",
    )
    checks["payments_used"] += 1
    return adjusted, verified


def translate(path, clean, row, minute, checks):
    signal = new_context(path, clean, minute)
    primary = shifted(path, signal)
    clean_shifted, payments = settlement(path, clean, row, primary, checks)
    result = ep.portable.one(primary, clean_shifted, payments)
    for k in (1, 3, 4):
        t = EARLY[k]
        retained = sum(age == t for age in path.ages)
        require(
            len(primary.indices(ORIGINAL[k])) == 1 + retained,
            "Lost a same-second entry or exit rank",
        )
        checks[f"ties_{t}"] += int(retained > 0)
    require(len(primary.ages) == bisect_right(path.ages, EARLY[-1]), "Post-expiry evidence")
    if result.conditional.outcome.allowed:
        require(
            result.conditional.early.min_out == primary.limit
            and result.conditional.early.visible == primary.visible,
            "Wrong early entry quote",
        )
    return result, payments is not None


def one(task):
    from . import lab_early_audit as audit

    minute, signal, tape, row, old, paid, period, creator = task
    asset = signal["jetton"]
    key = sha256(asset.upper().encode()).hexdigest()
    require(
        key == old.key == paid.key
        and asset == minute["jetton"]
        and minute["t0"] == signal["t0"] == paid.t0 == old.t0
        and signal["parameters"] == minute["parameters"]
        and before(minute["events"], 60)
        == (signal["s60"], signal["r60"], bool(signal["graduated_60s"]))
        and rb.allowed(old.t0),
        "Misaligned archived launch",
    )
    checks, standard, conditional = Counter(), Counter(), Counter()
    path = af.FreshPath(json.loads(tape), signal)
    clean = af.FreshPath((asset, row["records"], [], None), signal) if row is not None else None
    try:
        # A full recomputation of the minute anchor guards the source and the shared engine.
        ref = ep.portable.one(path, clean, row)
        require(
            ref.ordinary == old[2:] and ref.conditional == paid[2:], "Different reference payout"
        )
        pair, used = translate(path, clean, row, minute, checks)
        audit.check(path, [], pair.ordinary.outcome, standard)
        if used:
            audit.check(clean, row["claims"], pair.conditional.outcome, conditional)
        else:
            require(pair.ordinary == pair.conditional, "Payment sensitivity without evidence")
    except (ValueError, TypeError, IndexError) as err:
        raise ValueError(f"Unmatched clock at {key}: {err}") from err
    entry = {
        "key": key,
        "creator": creator,
        "t0": old.t0,
        "period": period,
        "eligible30": pair.conditional.outcome.allowed,
        "payments_used": used,
        "30": pair,
        "60": ref,
    }
    return entry, checks, standard, conditional


def jobs():
    design()
    tape = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    states = cv.rows()
    cases = ep.payments.chosen()
    marks = src.minutes()
    issuers = {
        x["jetton"]: (x["t0"], owners.owner({"owner": x["issuer"]}))
        for x in participants.interactions()
    }
    roster = [
        {"jetton": x["jetton"], "t0": x["t0"], "period": x["split"], "available": x["t0"] + END}
        for x in states
    ]
    held = {}
    for period, cutoff, rows in rd.folds(roster):
        for x in rows:
            require(
                x["jetton"] not in held and x["t0"] >= cutoff,
                "Duplicate fold or wrong decision order",
            )
            held[x["jetton"]] = period
    require(len(held) == N_TEST and len(issuers) == len(marks) == N, "Changed population")
    for i, (minute, signal, line, old, paid) in enumerate(
        zip(marks, states, tape.splitlines(), ep.ordinary.rows(), ep.rows(), strict=True)
    ):
        asset = signal["jetton"]
        stamp, owner = issuers.pop(asset)
        require(stamp == signal["t0"], "Different creator timing")
        yield (minute, signal, line, cases.pop(i, None), old, paid, held.pop(asset, None), owner)
    require(not cases and not held and not issuers, "Unmatched original rows")


def viewed(trial):
    head = ep.e.Result(*trial[0])
    pair = ep.portable.Trial(head, ep.g.Cell(*trial[1]), ep.g.Cell(*trial[2]))
    ep.ordinary.validate(ep.ordinary.Record("", 0, *pair))
    return pair


def trial(item, age, mode=PAYOUT):
    require(age in (30, 60) and mode in (ORDINARY, PAYOUT), "Unexpected clock or law")
    return viewed(item[str(age)][int(mode == PAYOUT)])


def flag(q):
    return int(q.low is not None and 5 * q.low >= TON)


def summary(rows):
    clocks = {}
    for mode in (ORDINARY, PAYOUT):
        arms = {age: [trial(row, age, mode) for row in rows] for age in (30, 60)}
        by_age = {}
        for age, values in arms.items():
            qs = [x.outcome for x in values if x.outcome.allowed]
            by_age[str(age)] = {
                "n": len(qs),
                "status": dict(Counter(q.status for q in qs)),
                "unavailable": len(rows) - len(qs),
                "positive": sum(flag(q) for q in qs),
                "upper20_finite": sum(q.high is not None and 5 * q.high >= TON for q in qs),
                "positive_cash": sum(q.low is not None and q.low > 0 for q in qs),
                "severe": sum(q.high is not None and 5 * q.high <= -TON for q in qs),
                "blocked": sum(x.late.blocked for x in values if x.outcome.allowed),
                "ties_entry": sum(q.entries > 1 for q in qs),
                "partial_refusal": sum(0 < q.misses < q.entries for q in qs),
                "multi_100": sum(q.low is not None and q.low >= TON for q in qs),
                "multi_300": sum(q.low is not None and q.low >= 3 * TON for q in qs),
                "multi_1000": sum(q.low is not None and q.low >= 10 * TON for q in qs),
            }
        cross = Counter()
        for a, b in zip(arms[30], arms[60], strict=True):

            def label(x):
                q = x.outcome
                if not q.allowed:
                    return "unavailable"
                if q.low is None:
                    return "open"
                return "hit" if flag(q) else "other"

            cross[label(a) + "_then_" + label(b)] += 1
        clocks[mode] = {**by_age, "intersection30_60": dict(cross)}
    return {"size": len(rows), **clocks}


def compute(workers):
    from . import lab_early_audit as audit

    require(digest(audit.__file__) == EARLY_AUDIT, "Changed unshifted oracle")
    allrows = []
    stats, standard, conditional = Counter(), Counter(), Counter()
    require(1 <= workers <= 6, "Invalid worker count")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for i, (entry, checks, ordinary, paid) in enumerate(pool.map(one, jobs(), chunksize=48), 1):
            allrows.append(entry)
            stats.update(checks)
            standard.update(ordinary)
            conditional.update(paid)
            if i % 2000 == 0:
                print("Verified", i, flush=True)
    require(
        len(allrows) == len({r["key"] for r in allrows}) == N and standard["checked"] > 0,
        "Incomplete clock panel or missing short-route audit",
    )
    test = [r for r in allrows if r["period"] is not None]
    scopes = {
        "all": summary(allrows),
        "held": summary(test),
        "december": summary([r for r in test if r["period"].startswith("dec")]),
        "periods": {
            p: summary([r for r in test if r["period"] == p])
            for p in sorted({r["period"] for r in test})
        },
    }
    ref = scopes["held"][PAYOUT]["60"]
    require(
        len(test) == N_TEST
        and ref["n"] == 9886
        and ref["positive"] == 89
        and ref["status"]["unknown"] == 155
        and scopes["all"][PAYOUT]["60"]["n"] == 14315,
        "Original 60-second baseline failed",
    )
    require(
        standard["checked"]
        + standard["skipped_request_cap"]
        + standard["skipped_unavailable"]
        + standard["skipped_source_tail"]
        + standard["skipped_unverified_quote"]
        == N
        and conditional["checked"]
        + conditional["skipped_request_cap"]
        + conditional["skipped_unverified_quote"]
        == stats["payments_used"]
        and all(
            r["closed"] + r["unverified_rows"] == r["checked"] for r in (standard, conditional)
        ),
        "Unaccounted short-history audit",
    )
    tape = b"".join(encode(r) for r in allrows)
    report = {
        "plan": PLAN,
        "execution_allowed": False,
        "historical_only": True,
        "checks": dict(stats),
        "short_path_audit": {ORDINARY: dict(standard), PAYOUT: dict(conditional)},
        "audit_sha256": digest(audit.__file__),
        "creators": digest(participants.SNAPSHOT),
        "panel": sha256(tape).hexdigest(),
        "summary": scopes,
    }
    return report, tape


def load(*, expected=None):
    from . import lab_early_audit as audit

    design()
    proof = read(BASE / "seal.json", expected)
    doc = read(BASE / "report.json", proof["report"])
    raw = unzip(BASE / "labels.jsonl.gz", MAX_BYTES)
    require(
        proof["plan"] == doc["plan"] == PLAN
        and digest(__file__) == proof["code"]
        and doc["audit_sha256"] == digest(audit.__file__)
        and proof["labels"] == doc["panel"] == sha256(raw).hexdigest()
        and not proof["execution_allowed"]
        and not doc["execution_allowed"],
        "Unsealed early labels",
    )
    entries = [json.loads(line) for line in raw.splitlines()]
    require(len(entries) == len({x["key"] for x in entries}) == N, "Changed early rows")
    return entries


def deliver(build, workers):
    report, tape = compute(workers)
    body = encode(report, pretty=True)
    seal = {
        "plan": PLAN,
        "code": digest(__file__),
        "execution_allowed": False,
        "report": sha256(body).hexdigest(),
        "labels": report["panel"],
    }
    if build:
        from ton_ml_window import save

        require(not (BASE / "seal.json").exists(), "Already sealed")
        save(BASE / "report.json", body)
        save(BASE / "labels.jsonl.gz", gzip.compress(tape, mtime=0))
        save(BASE / "seal.json", encode(seal, pretty=True))
    require(
        read(BASE / "seal.json") == seal
        and (BASE / "report.json").read_bytes() == body
        and len(load()) == N,
        "Changed earlier schedule results",
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("build", "verify"):
        mode.add_argument("--" + action, action="store_true")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    res = deliver(args.build, args.workers)
    print(res["summary"]["held"][PAYOUT])
    print("seal", digest(BASE / "seal.json"))
