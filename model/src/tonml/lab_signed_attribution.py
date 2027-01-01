"""Independent, post-hoc scheduler and cash attribution for the signed TON archive."""

from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random

from . import lab_policy_cash as official_cash
from . import lab_signed_value as published
from . import trigger_calibration_assess as official
from .core import END, HOME, TON, digest, encode, iso, read, require, utc
from .price_assess import unzip

BASE = HOME / "lab_signed_attribution"
PLAN = "eedeff5e5ffa2dec5d64b4994d49db4d9cc6bfa6d71fdb27a2a4c05fa7136ac1"
DAY = 86400
WEEK = 7 * DAY
FIRST = 50
WARMUP = "2026-07-11"
DECEMBER = utc("2026-12-01")
PROTECTED = utc("2026-12-28")
CONTROL, RANK, SIGNED, ZERO = TAGS = ("R1", "rank_diagnostic", "signed", "abstain")
BASE_COST = 6_967_256
PAIR_COST = 16_967_256
REFUSAL = 388_735


@dataclass(frozen=True)
class Launch:
    row: official.study.Observation
    score: float

    @property
    def decision(self):
        return self.row.time + 60

    @property
    def day(self):
        return self.decision // DAY * DAY


@dataclass(frozen=True)
class Choice:
    launch: Launch
    marked: bool
    reason: str

    @property
    def attempted(self):
        return self.reason == "attempt"


def design():
    plan = read(BASE / "plan.json", PLAN)
    seal = read(published.BASE / "seal.json", plan["source"])
    original = read(published.BASE / "plan.json", seal["plan"])
    require(
        plan["r1"] == official.study.base.SEAL == original["baseline"]
        and plan["official_adaptive_cash"] == official_cash.payout.SEAL == original["source_labels"]
        and plan["cash_audit"] == digest(official_cash.BASE / "seal.json") == original["r1_cash_audit"]
        and plan["scheduler_reference"] == digest(published.comparison.BASE / "seal.json")
        and plan["cap_bps"] == 500 == original["cap_bps"]
        and plan["stake"] == original["stake"] == TON
        and original["assumptions"]["pair"] == PAIR_COST
        and original["assumptions"]["refusal"] == REFUSAL
        and official.study.base.COST == BASE_COST
        and original["maturity"] == END
        and seal["code"] == digest(published.__file__)
        and seal["plan"] == published.PLAN
        and plan["network_requests"] == 0
        and plan["execution_allowed"]
        is original["execution_allowed"]
        is seal["execution_allowed"]
        is False,
        "Independent audit does not match frozen sources",
    )
    return plan, seal


def cash_bounds(q, *, with_fees):
    if q.status == "unknown":
        require(q.low is q.high is None, "Unresolved cash has an invented endpoint")
        return None
    if q.status == "miss":
        require(q.low == q.high == 0, "Refusal must have zero received cash")
        refusal = -REFUSAL if with_fees else 0
        return refusal, refusal
    require(q.status in ("strict", "bounded") and q.low <= q.high, "Unknown finite range")
    if not with_fees:
        return q.low, q.high
    low, high = (v - (PAIR_COST - BASE_COST) for v in (q.low, q.high))
    if q.misses:
        low, high = min(low, -REFUSAL), max(high, -REFUSAL)
    return low, high


def stressed(q, *, with_fees=True):
    z = cash_bounds(q, with_fees=with_fees)
    return z[0] if z is not None else -TON - (PAIR_COST if with_fees else BASE_COST)


def source(seal):
    raw = unzip(published.BASE / "scores.csv.gz", 8_000_000)
    require(sha256(raw).hexdigest() == seal["scores"], "Forecast sheet changed")
    submitted = {r["key"]: r for r in csv.DictReader(io.StringIO(raw.decode()))}
    reference = official.archive()
    outcomes = official_cash.connect(reference)
    frozen = read(published.BASE / "fits.json", seal["fits"])
    launches = []
    audit = {}
    for r in reference:
        tab = submitted.pop(r.key)
        q = outcomes[r.key].outcome
        p = float(tab["score"])
        require(
            tab["period"] == r.period
            and tab["creator"] == r.issuer
            and int(tab["blocked"]) == int(r.blocked)
            and int(tab["t0"]) == r.time < PROTECTED
            and int(tab["latest"]) == frozen[r.period]["latest"]
            and int(tab["latest"]) <= int(tab["cutoff"]) == frozen[r.period]["cutoff"] <= r.time
            and int(tab["stress_nt"]) == stressed(q)
            and 0 <= p <= 1
            and (not r.blocked or p == 0),
            "Held score, cash, or times differ",
        )
        launches.append(Launch(r, p))
        audit[r.key] = {k: tab[k] for k in TAGS}
    require(not submitted and len(launches) == 9886, "Wrong frozen universe")
    return launches, {k: v.outcome for k, v in outcomes.items()}, audit


def marks(rows):
    ordered = sorted(rows, key=lambda x: (x.decision, x.row.key))
    days = sorted({x.day for x in ordered if x.row.period != WARMUP})
    masks = {tag: {} for tag in TAGS}
    for day in days:
        previous = [x for x in ordered if x.decision < day and not x.row.blocked]
        recent = [x for x in previous if x.decision >= day - 14 * DAY]
        history = recent if len(recent) >= 100 else previous[-300:]
        for x in ordered:
            if x.day != day or x.row.period == WARMUP:
                continue
            universe = len(history) + 1
            control_p = x.row.rates[2]
            r1_rank = 1 + sum(y.row.rates[2] >= control_p for y in history)
            signed_rank = 1 + sum(y.score >= x.score for y in history)
            open_market = not x.row.blocked
            masks[CONTROL][x.row.key] = (
                open_market and 100 * r1_rank <= 2 * universe and control_p >= 0.005
            )
            masks[RANK][x.row.key] = open_market and 100 * signed_rank <= 2 * universe
            masks[SIGNED][x.row.key] = open_market and x.score > 0.5
            masks[ZERO][x.row.key] = False
    return masks


def schedule(rows, allowed, tag, outcomes, *, cap=None, hold=245, halt_unknown=False):
    pool = [x for x in rows if x.row.period != WARMUP]
    pool.sort(key=lambda x: (x.decision, -(x.row.rates[2] if tag == CONTROL else x.score), x.row.key))
    used = set()
    busy_until = -1
    accepted = 0
    halted = False
    result = {}
    for x in pool:
        key = x.row.key
        approved = allowed[key]
        identity = (x.row.issuer, x.day)
        if not approved:
            reason = "below_cutoff"
        elif halted:
            reason = "unresolved_halt"
        elif cap is not None and accepted >= cap:
            reason = "budget"
        elif x.decision <= busy_until:
            reason = "occupied"
        elif identity in used:
            reason = "issuer_limit"
        else:
            reason = "attempt"
            accepted += 1
            busy_until = x.row.time + hold
            used.add(identity)
            halted = halt_unknown and outcomes[key].status == "unknown"
        result[key] = Choice(x, approved, reason)
    return result


def copy_scope(ledger, predicate):
    return {k: x for k, x in ledger.items() if predicate(x.launch)}


def after_budget(ledger):
    sequence = [k for k, x in ledger.items() if x.attempted]
    early = set(sequence[:FIRST])
    return {
        k: Choice(x.launch, x.marked, "first_budget_excluded") if k in early else x
        for k, x in ledger.items()
    }


def sum_cash(picks, outcomes, fees):
    known_lo = known_hi = opened = 0
    for key in picks:
        q = outcomes[key]
        numbers = cash_bounds(q, with_fees=fees)
        if numbers is None:
            opened += 1
        else:
            z, y = numbers
            known_lo += z
            known_hi += y
    lost = opened * (TON + (PAIR_COST if fees else BASE_COST))
    return dict(
        open_n=opened,
        closed_nt=[known_lo, known_hi],
        total_nt=None if opened else [known_lo, known_hi],
        open_loss_nt=[known_lo - lost, known_hi - lost],
    )


def arm(choices, outcomes):
    picked = {k: x for k, x in choices.items() if x.attempted}
    supported = [x for x in choices.values() if not x.launch.row.blocked]
    values = [outcomes[key] for key in picked]
    by_issuer = Counter(x.launch.row.issuer for x in picked.values())
    by_day = Counter(x.launch.day for x in picked.values())
    statuses = Counter(q.status for q in values)
    return dict(
        population=len(choices),
        scoreable=len(supported),
        marked=sum(x.marked for x in choices.values()),
        attempts=len(picked),
        hits=sum(q.low is not None and 5 * q.low >= TON for q in values),
        severe=sum(q.high is not None and 5 * q.high <= -TON for q in values),
        unknown=statuses["unknown"],
        refused=statuses["miss"],
        known=len(picked) - statuses["unknown"],
        distinct_creators=len(by_issuer),
        distinct_days=len(by_day),
        max_from_one_creator=max(by_issuer.values(), default=0),
        max_in_one_day=max(by_day.values(), default=0),
        last_attempt_utc=iso(max(x.launch.decision for x in picked.values())) if picked else None,
        base=sum_cash(picked, outcomes, False),
        charges=sum_cash(picked, outcomes, True),
        reasons=dict(Counter(x.reason for x in choices.values())),
    )


def verify_schedules(launches, outcomes, audit, frozen):
    masks = marks(launches)
    whole, first, strict, dec = {}, {}, {}, {}
    for tag in TAGS:
        whole[tag] = schedule(launches, masks[tag], tag, outcomes)
        first[tag] = schedule(launches, masks[tag], tag, outcomes, cap=FIRST)
        strict[tag] = schedule(launches, masks[tag], tag, outcomes, hold=END, halt_unknown=True)
        dec[tag] = copy_scope(whole[tag], lambda x: x.row.period.startswith("dec"))
        require(
            all(audit[key][tag] == x.reason for key, x in whole[tag].items())
            and all(audit[x.row.key][tag] == "warmup" for x in launches if x.row.period == WARMUP),
            "Independently selected tape did not match archived reasons",
        )
        for name, book in (
            ("all", whole),
            ("first_50", first),
            ("strict_slot", strict),
            ("december", dec),
        ):
            expectation = frozen["decisions"][tag][name]
            measured = arm(book[tag], outcomes)
            require(
                all(
                    measured[k] == expectation[k]
                    for k in ("attempts", "hits", "unknown", "refused", "severe")
                )
                and measured["base"] == expectation["by_cost"]["base"]
                and measured["charges"] == expectation["by_cost"]["extra_pair_cost"],
                "Independent cash and attempt totals did not reproduce",
            )
    return whole, first, strict, dec


def week(day):
    return ((day + 3 * DAY) // WEEK) * WEEK - 3 * DAY


def grouped(ledgers, outcomes, group):
    by = defaultdict(lambda: {tag: {} for tag in ledgers})
    names = tuple(ledgers)
    for key in ledgers[names[0]]:
        position = group(ledgers[names[0]][key].launch)
        for tag in names:
            by[position][tag][key] = ledgers[tag][key]
    return {k: {tag: arm(v[tag], outcomes) for tag in names} for k, v in sorted(by.items())}


def contrast(per_group):
    return {
        k: s[RANK]["charges"]["open_loss_nt"][0] - s[CONTROL]["charges"]["open_loss_nt"][0]
        for k, s in per_group.items()
    }


def leave_one(contributions):
    total = sum(contributions.values())
    reduced = [total - value for value in contributions.values()]
    return dict(
        groups=len(reduced),
        total_before_nt=total,
        minimum_nt=min(reduced),
        maximum_nt=max(reduced),
        positive=sum(x > 0 for x in reduced),
        negative=sum(x < 0 for x in reduced),
        zero=sum(x == 0 for x in reduced),
        most_favorable_group=max(contributions, key=contributions.get),
        most_favorable_contribution_nt=max(contributions.values()),
    )


def top_winners(ledger, outcomes):
    picks = [(stressed(outcomes[k]), k, x.launch) for k, x in ledger.items() if x.attempted]
    strongest = sorted(picks, key=lambda x: (-x[0], x[1]))[:3]
    total = sum(s for s, _, _ in picks)
    return dict(
        top=[
            dict(key=k, at_utc=iso(x.decision), creator=x.row.issuer, stressed_lower_nt=v)
            for v, k, x in strongest
        ],
        total_nt=total,
        minus_best_nt=total - (strongest[0][0] if strongest else 0),
        minus_best_three_nt=total - sum(v for v, _, _ in strongest),
    )


def bootstrap(groups, counts):
    pool = [(counts[k], delta) for k, delta in sorted(groups.items())]
    rng = Random(29122026)
    values = []
    for _ in range(2000):
        drawn = rng.choices(pool, k=len(pool))
        values.append(1000 * sum(x for _, x in drawn) / sum(n for n, _ in drawn))
    values.sort()
    return dict(
        groups=len(pool), units="nanoton_per_1000_common_launches", q025=values[49], q975=values[1949]
    )


def compare(ledger, outcomes):
    a, b = [ledger[k] for k in (CONTROL, RANK)]
    require(set(a) == set(b) == set(ledger[ZERO]), "Arms do not share the same historical tape")
    opens = overlap = 0
    stress_edges = [0, 0]
    finite_edges = [0, 0]
    single = {}
    for key in a:
        sign = int(b[key].attempted) - int(a[key].attempted)
        overlap += int(a[key].attempted and b[key].attempted)
        q = outcomes[key]
        single[key] = sign * stressed(q)
        if sign == 0:
            continue
        bounds = cash_bounds(q, with_fees=True)
        lo, hi = bounds if bounds is not None else (-TON - PAIR_COST,) * 2
        vector = (lo, hi) if sign > 0 else (-hi, -lo)
        opens += int(bounds is None)
        for k, value in enumerate(vector):
            stress_edges[k] += value
            if bounds is not None:
                finite_edges[k] += value
    totals = {tag: arm(v, outcomes) for tag, v in ledger.items()}
    ctrl, rank = [totals[k]["charges"] for k in (CONTROL, RANK)]
    known_shift = rank["closed_nt"][0] - ctrl["closed_nt"][0]
    opened_shift = (ctrl["open_n"] - rank["open_n"]) * (TON + PAIR_COST)
    require(known_shift + opened_shift == sum(single.values()), "Wrong paired amount accounting")
    week_groups = grouped(ledger, outcomes, lambda x: week(x.day))
    issuer_groups = grouped(ledger, outcomes, lambda x: x.row.issuer)
    day_groups = grouped(ledger, outcomes, lambda x: x.day)
    time_blocks = grouped(ledger, outcomes, lambda x: x.day // (3 * DAY))
    cut = {
        "launch": leave_one(single),
        "day": leave_one(contrast(day_groups)),
        "utc_week": leave_one(contrast(week_groups)),
        "creator": leave_one(contrast(issuer_groups)),
    }
    contributions = sorted(single.items(), key=lambda x: (-x[1], x[0]))[:3]
    return dict(
        arms=totals,
        common_attempts=overlap,
        exclusive_unknown=opens,
        known_lower_delta_nt=known_shift,
        open_loss_delta_nt=opened_shift,
        stressed_lower_delta_nt=sum(single.values()),
        identified_paired_bounds_nt=stress_edges if opens == 0 else None,
        finite_only_paired_bounds_nt=finite_edges,
        stressed_paired_bounds_nt=stress_edges,
        exclusions=cut,
        paired_best=dict(
            top=[dict(key=k, contribution_nt=v) for k, v in contributions],
            without_best=sum(single.values()) - contributions[0][1],
            without_best_three=sum(single.values()) - sum(v for _, v in contributions),
        ),
        time_blocks=bootstrap(
            contrast(time_blocks), {k: v[CONTROL]["population"] for k, v in time_blocks.items()}
        ),
        creators=bootstrap(
            contrast(issuer_groups), {k: v[CONTROL]["population"] for k, v in issuer_groups.items()}
        ),
        weeks={
            iso(k): dict(arms=v, stress_delta_nt=contrast({k: v})[k]) for k, v in week_groups.items()
        },
        creator_groups={
            k: dict(arms=v, stress_delta_nt=contrast({k: v})[k])
            for k, v in issuer_groups.items()
            if v[CONTROL]["attempts"] or v[RANK]["attempts"]
        },
        best_absolute={tag: top_winners(ledger[tag], outcomes) for tag in (CONTROL, RANK)},
    )


def research(plan, seal):
    rows, outcomes, audit = source(seal)
    frozen = read(published.BASE / "report.json", seal["report"])
    whole, first, strict, _ = verify_schedules(rows, outcomes, audit, frozen)
    names = (CONTROL, RANK, ZERO)

    def project(ledgers):
        return {k: ledgers[k] for k in names}

    full = project(whole)
    early = project(first)
    until = min(
        max(v.launch.decision for v in early[tag].values() if v.attempted) for tag in (CONTROL, RANK)
    )
    calendar = {tag: copy_scope(ledger, lambda x: x.decision <= until) for tag, ledger in full.items()}
    tail = {tag: after_budget(ledger) for tag, ledger in full.items()}
    december = {
        tag: copy_scope(ledger, lambda x: x.decision >= DECEMBER) for tag, ledger in full.items()
    }
    scopes = {
        "uncapped": full,
        "first50": early,
        "after_first50": tail,
        "common_calendar": calendar,
        "strict": project(strict),
        "december": december,
    }
    comparison = {scope: compare(v, outcomes) for scope, v in scopes.items()}
    principal = whole[SIGNED]
    primary = arm(principal, outcomes)
    strongest = top_winners(principal, outcomes)
    require(
        primary["attempts"] == 13 and primary["charges"]["open_loss_nt"][0] == strongest["total_nt"],
        "Primary signed 13-attempt cash differs",
    )
    periods = grouped(full, outcomes, lambda x: x.row.period)
    return dict(
        plan=PLAN,
        source=plan["source"],
        execution_allowed=False,
        network_requests=0,
        trained=False,
        n=len(rows),
        replayed_decision_reason_rows=len(full[CONTROL]),
        common_first50_utc_inclusive=iso(until),
        comparisons=comparison,
        period_contrasts={
            k: dict(arms=v, stress_delta_nt=contrast({k: v})[k]) for k, v in periods.items()
        },
        primary_signed=dict(
            summary=primary, zero=arm(whole[ZERO], outcomes), winner_attribution=strongest
        ),
    )


def deliver(path, *, publish=False):
    plan, seal = design()
    result = research(plan, seal)
    raw = encode(result, pretty=True)
    attestation = dict(
        plan=PLAN,
        report=sha256(raw).hexdigest(),
        forecast_source=plan["source"],
        execution_allowed=False,
    )
    if publish:
        path.mkdir(parents=True, exist_ok=True)
        for name, content in (("report.json", raw), ("seal.json", encode(attestation, pretty=True))):
            with (path / name).open("xb") as file:
                file.write(content)
    require(
        read(path / "seal.json") == attestation and (path / "report.json").read_bytes() == raw,
        "Independent attribution did not reproduce",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    result = deliver(args.out, publish=args.build)
    for key, item in result["comparisons"].items():
        print(
            key,
            {tag: (v["attempts"], v["charges"]["open_loss_nt"][0]) for tag, v in item["arms"].items()},
            "paired delta",
            item["stressed_lower_delta_nt"],
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        sys.exit(f"Проверка остановлена до публикации. {exc}")
