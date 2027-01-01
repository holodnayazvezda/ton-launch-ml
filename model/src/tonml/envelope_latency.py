"""Audit only the sealed hybrid snapshot signals. No portfolio, model or order API."""

from __future__ import annotations

import argparse
import csv
import io
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
from itertools import product

from . import envelope as model
from . import pilot_execution as pe
from . import response_bounds as rb
from .core import HOME, TON, encode, iso, read, require
from .pilot_execution_replay import Case

BASE = HOME / "envelope_latency"
TAPE = BASE / "requests.jsonl.gz"
PLAN = "83c2ac6ec5f5c74d3101aa1425747577ab93d24f42ec36b9b476a692b9dd598c"
TAPE_SHA = "81d00f2db108e45858cfd5ac7ed86f34445c9146a303bdf4a106021e29637df8"
SEAL = "8041b19321ebfd862232a21528e92c1a750a9595d113569a1e80b70e459a741a"
TAG = "hybrid"
WIDE = (None, None)
CLOCKS = (*pe.CLOCKS, WIDE)


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        (spec["envelope"], spec["response"], spec["pilot"]) == (model.SEAL, rb.SEAL, pe.LOCK)
        and spec["tag"] == TAG
        and spec["execution_allowed"] is False
        and tuple(spec["entry"]) == pe.ENTRIES
        and tuple(spec["exit"]) == pe.EXITS
        and tuple(spec["roundtrip_nt"]) == pe.ROUND_TRIP
        and tuple(spec["per_miss_nt"]) == pe.PER_MISS
        and (spec["stake_nt"], spec["cap_bps"], spec["base_cost_nt"]) == (TON, rb.CAP, rb.COST)
        and model.release()[1]["selected"] == TAG,
        "Unexpected latency audit",
    )
    return spec


def published():
    return {TAG: model.report()["checks"][TAG]}


def signals():
    """Repeat each historical decision from the original fitted folds."""
    from . import envelope_assess as verify
    from . import participants

    spec = design()
    doc = model.report()
    rows, fits = verify.replay(model.BASE)
    require(
        len(rows) == spec["n"]
        and fits == doc["training"]
        and sha256(verify.table(rows)).hexdigest() == model.release()[1]["scores"],
        "Envelope probabilities changed",
    )
    available = [r for r in rows if r["visible"]]
    seen = [r for r in available if r[TAG]["positive_low"] >= 0.1 and r[TAG]["down20_high"] <= 0.15]
    selected = pe.reserve(seen, rb.EXIT)
    expected = published()[TAG]
    require(
        len(selected) == spec["expected"]
        and verify.select(available, TAG) == expected
        and sha256(encode([r["jetton"] for r in selected])).hexdigest() == expected["signals"],
        "Fixed watch policy or selected keys changed",
    )
    owners = {r["jetton"]: r["issuer"] for r in participants.interactions()}
    states = {r["jetton"]: r for r in pe.c.rows()}
    result = []
    for r in selected:
        a = r["jetton"]
        require(pe.approved(r["t0"]) and r["cutoff"] <= r["t0"], "Unapproved historical signal")
        marked = pe.joint.observation(states[a])
        result.append(
            dict(
                jetton=a,
                t0=r["t0"],
                period=r["period"],
                sender=owners[a],
                methods=[TAG],
                mark=marked["net"],
                cap=marked["band"] <= pe.joint.MAIN,
                positive_low=r[TAG]["positive_low"],
                down20_high=r[TAG]["down20_high"],
            )
        )
    return result


def reconstruct():
    from .pilot_execution_source import reconstruct as source

    return pe.body(source(signals(), (TAG,), published()))


def alternatives(case, clock):
    """Placements are a set of possible histories, never equiprobable simulations."""
    if clock == WIDE:
        values = case.placements(True)
    else:
        entry, exit_age = clock
        require(clock in pe.CLOCKS, "Unregistered clock")
        positions = [
            range(bisect_left(case.ages, t), bisect_right(case.ages, t) + 1) for t in (entry, exit_age)
        ]
        values = ((i, j, case.at(i, j)) for i, j in product(*positions))
    return [(x.reason, case.enclose(i, j, x)) for i, j, x in values]


def price(paths, roundtrip=rb.COST, refusal=0):
    """Replace the overhead inside each rank. A missed price cannot incur the full round trip."""
    reasons = Counter()
    lows, highs = [], []
    opened = 0
    for reason, box in paths:
        reasons[box.reason or reason] += 1
        if box.reason:
            opened += 1
        elif reason == "miss":
            lows.append(-refusal)
            highs.append(-refusal)
        else:
            lows.append(box.lower + rb.COST - roundtrip)
            highs.append(box.upper + rb.COST - roundtrip)
    n = len(paths)
    require(n > 0 and n == len(lows) + opened, "Incomplete latency paths")
    if opened:
        status = "unknown"
        low = high = None
    else:
        status = (
            "miss" if reasons["miss"] == n else "strict" if reasons["known"] == n == 1 else "bounded"
        )
        low, high = min(lows), max(highs)
        require(not reasons["miss"] or low <= -refusal <= high, "Rejection disappeared from range")
    return dict(
        n=n,
        status=status,
        low_nt=low,
        high_nt=high,
        misses=reasons["miss"],
        open_ranks=opened,
        reasons=dict(reasons),
        adverse_nt=-(TON + roundtrip) if opened else low,
    )


def amounts(pairs):
    supported = [r for _, r in pairs if r["low_nt"] is not None]
    strict = [r["low_nt"] for r in supported if r["status"] == "strict"]
    return dict(
        n=len(pairs),
        closed=len(supported),
        open=len(pairs) - len(supported),
        lower_nt=sum(r["low_nt"] for r in supported) if supported else None,
        upper_nt=sum(r["high_nt"] for r in supported) if supported else None,
        adverse_nt=sum(r["adverse_nt"] for _, r in pairs) if pairs else None,
        lower_positive=sum(r["low_nt"] > 0 for r in supported),
        upper_positive_closed=sum(r["high_nt"] > 0 for r in supported),
        lower_up20=sum(5 * r["low_nt"] >= TON for r in supported),
        strict=len(strict),
        strict_nt=sum(strict) if strict else None,
        strict_positive=sum(v > 0 for v in strict),
        status=dict(Counter(r["status"] for _, r in pairs)),
    )


def sensitivity(pairs, nominal_best):
    closed = sorted([(s, r) for s, r in pairs if r["low_nt"] is not None], key=lambda v: -v[1]["low_nt"])

    def without(field):
        recorded = Counter()
        for s, r in closed:
            recorded[field(s)] += r["low_nt"]
        return {
            key: sum(recorded.values()) - value if len(recorded) > 1 else None
            for key, value in recorded.items()
        }

    return dict(
        best=closed[0][0]["jetton"] if closed else None,
        best_nt=closed[0][1]["low_nt"] if closed else None,
        without_best_nt=amounts(closed[1:])["lower_nt"],
        without_top3_nt=amounts(closed[3:])["lower_nt"],
        without_nominal_best=amounts([(s, r) for s, r in pairs if s["jetton"] != nominal_best]),
        without_day_nt=without(lambda s: iso(s["t0"])[:10]),
        without_sender_nt=without(lambda s: s["sender"][:16]),
    )


STRESS = "04138829b7f42cc530020ea4b02ffa769c0d12df57f4d3e6b0b2cb17b8e70c6d"


def optional(case):
    """Stress the original fixed prefix, retaining the exact entry rank and all later order minima."""
    from . import wallet_limits as b
    from .pilot_execution_replay import transact

    params = b.Curve(**case.p)
    boxes = []
    idle = []
    for i, j, outcome in case.placements(True):
        if outcome.reason == "miss":
            idle.append((outcome.reason, b.Interval(0, 0)))
            boxes.append(idle[-1])
            continue
        if outcome.cap is None or j >= len(case.states):
            idle.append(("open", b.Interval(None, None, "unknown")))
            boxes.append(idle[-1])
            continue
        qty, entry = transact(case.p, case.states[i], True, TON)
        out, _ = transact(case.p, entry, False, qty)
        require(out is not None, "Immediate round trip unavailable")
        flat = out - TON - rb.COST
        idle.append(("idle", b.Interval(flat, flat)))
        pos = b.Position(params.alpha - entry[0], params.beta + entry[1], qty)
        orders = [b.Order(*o[:8]) for o in case.calls[i:j]]
        expanded = b.limits(params, pos, orders, optional_buys=True, cost_basis=TON + rb.COST)
        require(
            expanded.reason is not None or expanded.lower <= flat <= expanded.upper,
            "No-request path unexpectedly excluded",
        )
        boxes.append(("optional", expanded))
    return price(boxes), price(idle)


def exact(case):
    mechanism = case.mechanism()
    require(mechanism is not None, "Missing best-key conflict")
    results = []
    for i, j, outcome in case.placements(True):
        k = outcome.conflict
        if k is None or j - k > 10:
            continue
        interval = case.enclose(i, j, outcome)
        if interval.reason is not None:
            continue
        values = list(case.exact_subsets(i, j, k))
        require(
            values and interval.lower <= min(values) <= max(values) <= interval.upper,
            "Best path subset check failed",
        )
        results.append(
            dict(
                entry_rank=i,
                exit_rank=j,
                suffix=j - k,
                terminal_states=len(values),
                lower_nt=min(values),
                upper_nt=max(values),
            )
        )
    return dict(mechanism=mechanism, exact_after_conflict=results)


def strict_stress(pairs, cost, miss):
    return sum(
        r["low_nt"] if r["status"] == "strict" else -miss if r["status"] == "miss" else -(TON + cost)
        for _, r in pairs
    )


def assess(cache, clock, nominal_best):
    kept = pe.reserve([r.signal for r in cache], clock[1] or max(pe.EXITS))
    keys = {r["jetton"] for r in kept}
    paths = [(x.signal, alternatives(x, clock)) for x in cache if x.signal["jetton"] in keys]
    pairs = [(s, price(options)) for s, options in paths]
    costs = []
    for charge, miss in product(pe.ROUND_TRIP, pe.PER_MISS):
        test = [(s, price(options, charge, miss)) for s, options in paths]
        costs.append(
            dict(
                charge=charge,
                miss=miss,
                **amounts(test),
                strict_stress_nt=strict_stress(test, charge, miss),
                without_nominal_best_nt=amounts(
                    [(s, r) for s, r in test if s["jetton"] != nominal_best]
                )["lower_nt"],
            )
        )
    return dict(
        entry=clock[0],
        exit=clock[1],
        drops=len(cache) - len(pairs),
        **amounts(pairs),
        strict_stress_nt=strict_stress(pairs, rb.COST, 0),
        sensitivity=sensitivity(pairs, nominal_best),
        costs=costs,
        periods={k: amounts([(s, r) for s, r in pairs if s["period"] == k]) for k in pe.NAMES},
    )


def december():
    """Same two December folds, unchanged policy. A missing signal is never a measured loss."""
    from .price_assess import unzip

    raw = unzip(model.BASE / "scores.csv.gz", 20_000_000)
    require(sha256(raw).hexdigest() == model.release()[1]["scores"], "Stale envelope scores")
    rows = [r for r in csv.DictReader(io.StringIO(raw.decode())) if r["period"] in pe.NAMES[-2:]]
    expected = model.report()["december"][TAG]
    require(
        len(rows) == expected["n"]
        and sum(int(r["y_positive_low"]) for r in rows)
        == expected["events"]["positive_low"]["positive"],
        "Different December coverage",
    )

    def summary(part):
        visible = [r for r in part if int(r["visible"])]
        upside = lambda r: float(r[TAG + "_positive_low"]) >= 0.1
        safe = lambda r: float(r[TAG + "_down20_high"]) <= 0.15
        accepted = [r for r in visible if upside(r) and safe(r)]
        return dict(
            n=len(part),
            visible=len(visible),
            passed_upside=sum(map(upside, visible)),
            passed_severe_risk=sum(map(safe, visible)),
            accepted=len(accepted),
            lower_positive=sum(int(r["y_positive_low"]) for r in part),
            upper_positive_supported=sum(
                int(r["y_positive_high"]) - int(r["y_unsupported"]) for r in part
            ),
            lower_up20=sum(int(r["y_up20_low"]) for r in part),
            open=sum(int(r["y_unsupported"]) for r in part),
            selected_positive=sum(int(r["y_positive_low"]) for r in accepted),
        )

    return {
        "all": summary(rows),
        **{k: summary([r for r in rows if r["period"] == k]) for k in pe.NAMES[-2:]},
    }


def compute(*, sources=False):
    spec = design()
    stress = read(BASE / "assumptions.json", STRESS)
    require(
        stress["base"] == PLAN and stress["execution_allowed"] is False, "Changed stress assumptions"
    )
    raw = pe.unpack(TAPE, TAPE_SHA)
    if sources:
        require(reconstruct() == pe.body(raw), "Different original selection or master requests")
    selected = [r["signal"] for r in raw]
    metadata = published()
    states, old = pe.references(selected, (TAG,), metadata)
    cache = [Case(r, states[r["signal"]["jetton"]], old[r["signal"]["jetton"]]) for r in raw]
    baseline = {row["jetton"]: row for row in rb.rows() if row["jetton"] in states}
    require(len(cache) == len(baseline) == spec["expected"], "Incomplete ledger")
    best = max(cache, key=lambda x: baseline[x.signal["jetton"]]["low_nt"])
    winner = best.signal["jetton"]
    ledger = []
    boxes = []
    idle = []
    for case in cache:
        s = case.signal
        ref = baseline[s["jetton"]]
        require(
            s["positive_low"] >= 0.1 and s["down20_high"] <= 0.15 and ref["visible"], "Unselected signal"
        )
        extended, flat = optional(case)
        boxes.append((s, extended))
        idle.append((s, flat))
        for clock in CLOCKS:
            result = price(alternatives(case, clock))
            if clock == pe.NOMINAL:
                require(
                    all(
                        result[key] == ref[key]
                        for key in ("status", "low_nt", "high_nt", "misses", "open_ranks")
                    )
                    and result["n"] == ref["ranks"],
                    "Nominal response bounds changed",
                )
            ledger.append(
                dict(
                    jetton=s["jetton"],
                    utc=iso(s["t0"]),
                    sender=s["sender"][:16],
                    period=s["period"],
                    positive_low=s["positive_low"],
                    down20_high=s["down20_high"],
                    entry=clock[0] or "65-75",
                    exit=clock[1] or "245-255",
                    **{k: v for k, v in result.items() if k != "reasons"},
                    reasons=encode(result["reasons"]).decode().strip(),
                )
            )
    clocks = [assess(cache, clock, winner) for clock in CLOCKS]
    base = clocks[0]
    known = metadata[TAG]["fixed"]
    require(
        base["n"] == known["n"]
        and base["status"] == known["status"]
        and base["lower_nt"] / TON == known["low_on_supported"]
        and base["upper_nt"] / TON == known["high_on_supported"]
        and base["sensitivity"]["without_best_nt"] / TON == known["low_without_best"],
        "Envelope summary no longer reproduced",
    )
    return dict(
        plan=PLAN,
        stress=STRESS,
        tape=TAPE_SHA,
        n=spec["n"],
        signals=metadata[TAG]["signals"],
        visible=metadata[TAG]["snapshot"],
        candidates=metadata[TAG]["candidates"],
        overlaps=metadata[TAG]["overlap"],
        calls=sum(len(x.calls) for x in cache),
        unsupported=sum(bool(x.tail) for x in cache),
        oracle_checks=sum(len(x.oracle) for x in cache),
        best=winner,
        best_utc=iso(best.signal["t0"]),
        clocks=clocks,
        december=december(),
        optional_from_entry=amounts(boxes),
        all_cancel=amounts(idle),
        best_detail=exact(best),
        execution_allowed=False,
    ), pe.as_csv(ledger)


def report():
    require(SEAL, "Latency report not sealed")
    seal = read(BASE / "seal.json", SEAL)
    require(seal["plan"] == PLAN and seal["execution_allowed"] is False, "Unexpected latency release")
    return read(BASE / "report.json", seal["report"])


def verify(*, sources=False):
    doc = report()
    fresh, ledger = compute(sources=sources)
    require(
        fresh == doc
        and sha256(ledger).hexdigest() == read(BASE / "seal.json", SEAL)["ledger"]
        and (BASE / "clocks.csv").read_bytes() == ledger,
        "Timing audit mismatch",
    )
    return doc


def show(doc):
    print("Conditional bounds in TON, fixed hybrid signals. No real orders.")
    print("entry    exit       n  strict      low      high    low ex best")
    for x in doc["clocks"]:
        print(
            f"{x['entry'] or '65..75':>6} {x['exit'] or '245..255':>8} {x['n']:4} {x['strict']:7} {x['lower_nt'] / TON:+9.5f} {x['upper_nt'] / TON:+9.5f} {x['sensitivity']['without_best_nt'] / TON:+12.5f}"
        )
    print("December candidates", doc["december"]["all"]["accepted"], "/", doc["december"]["all"]["n"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        action="store_true",
        help="Reconstruct historical decisions and raw requests, offline",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = verify(sources=args.sources)
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        show(doc)


if __name__ == "__main__":
    main()
