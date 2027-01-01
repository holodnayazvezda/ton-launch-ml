"""Attribute historical held differences between early and original R1 policies."""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

from . import lab_early_clock as clocks
from . import lab_early_fit as fit
from . import lab_early_policy as rules
from . import lab_ordinal_policy as ordinal
from . import lab_policy_cash as cash
from . import lab_signed_attribution as reference
from . import lab_signed_value as signed
from .core import END, HOME, digest, encode, iso, read, require, utc
from .price_assess import unzip

BASE = HOME / "lab_early_attribution"
PLAN = "b8a45c5e68288450b44d40a8f8af258027185c3f4946fbc5a48aeaae4f530295"
DAY = rules.policy.DAY
PROTECTED = utc("2026-12-28")
WINDOWS = ("all", "first_50", "december", "strict_slot")
AGES = {"early": 30, "minute": 60, "r1": 60}


@dataclass(frozen=True)
class Launch:
    key: str
    t0: int
    creator: str
    period: str
    outcomes: dict
    blocked: dict
    score: dict


def _week(launch):
    day = launch.t0 // DAY
    return iso(((day + 3) // 7 * 7 - 3) * DAY)[:10]


def _read_sources(plan):
    pins = plan["pins"]
    seal = read(fit.BASE / "seal.json", pins["fit"])
    labels = clocks.load(expected=pins["clock"])
    old_seal = read(signed.BASE / "seal.json", pins["signed_reference"])
    report = read(fit.BASE / "report.json", seal["report"])
    checkpoints = read(fit.BASE / "fits.json", seal["fits"])
    raw = unzip(fit.BASE / "scores.csv.gz", 12_000_000)
    require(
        seal["code"] == digest(fit.__file__)
        and pins["policy"] == digest(rules.__file__) == report["policy"]
        and pins["clock"] == report["labels"] == fit.LABELS
        and old_seal["code"] == digest(signed.__file__)
        and report["plan"] == seal["plan"] == fit.PLAN
        and digest(fit.BASE / "plan.json") == fit.PLAN
        and sha256(raw).hexdigest() == seal["scores"]
        and not any(x["execution_allowed"] for x in (plan, report, seal, old_seal)),
        "Changed early fit source",
    )
    official_rows, official_labels, old_choices = reference.source(old_seal)
    official = {row.row.key: row.row for row in official_rows}
    old_report = read(signed.BASE / "report.json", old_seal["report"])
    rows = {}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        age, key = row["age"], row["key"]
        require(age in ("30", "60") and (age, key) not in rows, "Duplicate or unknown forecast")
        rows[age, key] = row
    result = []
    reasons = {name: {} for name in AGES}
    for label in labels:
        if label["period"] is None:
            continue
        key, t0, creator, period = (label[k] for k in ("key", "t0", "creator", "period"))
        require(t0 + END < PROTECTED, "Outcome crosses the historical boundary")
        outcomes, blocked, scores = {}, {}, {}
        for arm in ("early", "minute"):
            age = AGES[arm]
            row = rows.pop((str(age), key), None)
            replay = clocks.trial(label, age)
            q = replay.outcome
            require(q.allowed == (row is not None), "Forecast and label availability differ")
            if not q.allowed:
                continue
            meta = checkpoints[str(age)][period]["meta"]
            require(
                row["creator"] == creator
                and row["period"] == period
                and int(row["t0"]) == t0
                and int(row["latest"]) == meta["latest"] <= int(row["cutoff"]) == meta["cutoff"] <= t0
                and bool(int(row["blocked"])) == replay.early.blocked == replay.late.blocked
                and int(row["actual"]) == clocks.flag(q)
                and row["status"] == q.status
                and (int(row["low_nt"]) if row["low_nt"] else None) == q.low
                and (int(row["high_nt"]) if row["high_nt"] else None) == q.high
                and int(row["stress_nt"]) == signed.stress(q),
                "Forecast does not match causal held source",
            )
            outcomes[age] = q
            blocked[arm] = replay.early.blocked
            scores[arm] = float(row["network"])
            reasons[arm][key] = row["network_choice"]
        anchor = official.pop(key, None)
        require((60 in outcomes) == (anchor is not None), "Original held row set differs")
        if anchor is not None:
            require(
                (anchor.time, anchor.period, anchor.issuer, anchor.blocked)
                == (t0, period, creator, blocked["minute"])
                and outcomes[60] == official_labels[key],
                "Same-clock original outcome differs",
            )
            scores["r1"] = anchor.rates[2]
            blocked["r1"] = anchor.blocked
            reasons["r1"][key] = old_choices[key]["R1"]
        result.append(Launch(key, t0, creator, period, outcomes, blocked, scores))
    require(not rows and not official and len(result) == clocks.N_TEST, "Incomplete held join")
    expected = {
        arm: report["arms"][str(AGES[arm])]["decisions"]["network"] for arm in ("early", "minute")
    }
    expected["r1"] = old_report["decisions"]["R1"]
    return sorted(result, key=lambda x: (x.t0, x.key)), reasons, expected


def _schedules(rows, reasons, expected):
    output = {}
    for arm, age in AGES.items():
        replay_inputs = [
            dict(
                key=x.key,
                t0=x.t0,
                creator=x.creator,
                period=x.period,
                blocked=x.blocked[arm],
                score=x.score[arm],
                outcome=x.outcomes[age],
            )
            for x in rows
            if arm in x.score
        ]
        verified, decisions = rules.evaluate(replay_inputs, age, "growth")
        require(decisions == reasons[arm], "Archived decisions did not replay")
        launches = rules._launches(replay_inputs, age)
        marks = rules._marks(launches, "growth")
        held = [x for x in launches if x.period != rules.policy.WARMUP]
        all_choices = rules._schedule(held, marks)
        windows = {
            "all": all_choices,
            "first_50": rules._schedule(held, marks, budget=rules.BUDGET),
            "december": [c for c in all_choices if c.launch.period.startswith("dec")],
            "strict_slot": rules._schedule(held, marks, strict=True),
        }
        output[arm] = {}
        for window, choices in windows.items():
            saved = expected[arm][window]
            require(
                all(
                    verified[window][key] == saved[key]
                    for key in ("attempts", "hits", "by_cost", "lower_cash_path")
                )
                and len(choices) == saved["evaluation_launches"],
                "Archived outcomes did not replay",
            )
            selection = {c.launch.key for c in choices if c.attempted}
            require(len(selection) == saved["attempts"], "Selection is incomplete")
            output[arm][window] = selection
    return output


def _value(q):
    return cash.totals([q], pair=signed.PAIR, refusal=signed.REFUSAL)["open_loss_nt"][0]


def _selection(rows, keys, age):
    outcomes = [x.outcomes[age] for x in rows if x.key in keys]
    return _outcomes(outcomes)


def _outcomes(outcomes):
    baseline = cash.totals(outcomes)
    above = cash.totals(outcomes, pair=signed.PAIR, refusal=signed.REFUSAL)
    status = Counter(q.status for q in outcomes)
    require(
        len(outcomes) == sum(status.values()) and above["open_n"] == status["unknown"],
        "Cash roster differs",
    )
    return {
        "attempts": len(outcomes),
        "hits": sum(clocks.flag(q) for q in outcomes),
        "severe": sum(cash.endpoints(q)[4] for q in outcomes),
        "refused": status["miss"],
        "open": status["unknown"],
        "status": dict(sorted(status.items())),
        "with_known_costs": baseline,
        "with_extra_costs": above,
        "stress_lower_nt": above["open_loss_nt"][0],
        "open_component_nt": above["open_loss_nt"][0] - above["closed_nt"][0],
    }


def _contributions(launches, deltas, group):
    scores = defaultdict(lambda: [0, 0, 0])
    for launch, (value, open_value) in zip(launches, deltas, strict=True):
        if value == open_value == 0:
            continue
        name = group(launch)
        scores[name][0] += value
        scores[name][1] += open_value
        scores[name][2] += 1
    ordered = sorted(scores.items())
    if not ordered:
        return {"groups": 0, "positive_groups": 0, "best": None, "worst": None, "without_best_nt": 0}
    total = sum(v[0] for _, v in ordered)
    positive = sum(v[0] for _, v in ordered if v[0] > 0)
    best = max(ordered, key=lambda pair: pair[1][0])
    worst = min(ordered, key=lambda pair: pair[1][0])

    def item(label, values):
        return {
            "id": label,
            "delta_nt": values[0],
            "open_delta_nt": values[1],
            "changed_launches": values[2],
        }

    return {
        "groups": len(ordered),
        "positive_groups": sum(v[0] > 0 for _, v in ordered),
        "positive_sum_nt": positive,
        "best": item(*best),
        "worst": item(*worst),
        "best_share_of_positive": best[1][0] / positive if positive else None,
        "without_best_nt": total - max(0, best[1][0]),
    }


def _transition(common, left_keys, right_keys, left_age, right_age):
    output = {}
    for name in ("all", "shared_pick", "left_only_pick", "right_only_pick", "neither"):
        output[name] = {field: Counter() for field in ("hits", "status", "trigger", "blocked")}
    for x in common:
        a, b = x.outcomes[left_age], x.outcomes[right_age]
        left, right = x.key in left_keys, x.key in right_keys
        group = (
            "shared_pick"
            if left and right
            else "left_only_pick"
            if left
            else "right_only_pick"
            if right
            else "neither"
        )
        row = {
            "hits": (clocks.flag(a), clocks.flag(b)),
            "status": (a.status, b.status),
            "trigger": (a.trigger, b.trigger),
            "blocked": (int(x.blocked["early"]), int(x.blocked["minute"])),
        }
        for field, (aa, bb) in row.items():
            token = f"{aa}->{bb}"
            output["all"][field][token] += 1
            output[group][field][token] += 1
    return output


def _paired_window(rows, left, right, picks, *, all_diagnostics=False):
    left_age, right_age = AGES[left], AGES[right]
    left_keys, right_keys = picks[left], picks[right]
    common = [x for x in rows if left in x.score and right in x.score]
    only = [x for x in rows if (left in x.score) != (right in x.score)]
    pair = {"left": left, "right": right}
    pair["native"] = {
        left: _selection(rows, left_keys, left_age),
        right: _selection(rows, right_keys, right_age),
    }
    pair["common"] = {
        "left_pick_left_clock": _selection(common, left_keys, left_age),
        "left_pick_right_clock": _selection(common, left_keys, right_age),
        "right_pick_left_clock": _selection(common, right_keys, left_age),
        "right_pick_right_clock": _selection(common, right_keys, right_age),
    }
    aa, ab, ba, bb = (x["stress_lower_nt"] for x in pair["common"].values())
    native = pair["native"][left]["stress_lower_nt"] - pair["native"][right]["stress_lower_nt"]
    only_left = _selection(only, left_keys, left_age)
    only_right = _selection(only, right_keys, right_age)
    require(
        native == aa - bb + only_left["stress_lower_nt"] - only_right["stress_lower_nt"],
        "Unpaired cash sum",
    )
    require((aa - ab) + (ba - bb) + (aa - ba) + (ab - bb) == 2 * (aa - bb), "Cash attribution sum")
    pair["decomposition"] = {
        "native_delta_nt": native,
        "common_delta_nt": aa - bb,
        "clock_delta_on_left_picks_nt": aa - ab,
        "clock_delta_on_right_picks_nt": ba - bb,
        "pick_delta_at_left_clock_nt": aa - ba,
        "pick_delta_at_right_clock_nt": ab - bb,
        "twice_symmetric_clock_component_nt": aa - ab + ba - bb,
        "twice_symmetric_pick_component_nt": aa - ba + ab - bb,
        "native_open_delta_nt": pair["native"][left]["open_component_nt"]
        - pair["native"][right]["open_component_nt"],
        "common_open_delta_nt": pair["common"]["left_pick_left_clock"]["open_component_nt"]
        - pair["common"]["right_pick_right_clock"]["open_component_nt"],
    }
    pair["support"] = {
        "common": len(common),
        "both_unblocked": sum(not x.blocked[left] and not x.blocked[right] for x in common),
        "left_only": sum(left in x.score for x in only),
        "right_only": sum(right in x.score for x in only),
        "neither": len(rows) - len(common) - len(only),
        "left_only_outcomes": only_left,
        "right_only_outcomes": only_right,
        "same_pick": len(left_keys & right_keys),
        "left_only_pick": len(left_keys - right_keys),
        "right_only_pick": len(right_keys - left_keys),
    }
    weekly = defaultdict(list)
    native_robust = []
    for x in rows:
        a = x.outcomes[left_age] if x.key in left_keys else None
        b = x.outcomes[right_age] if x.key in right_keys else None
        av = _value(a) if a is not None else 0
        bv = _value(b) if b is not None else 0
        native_robust.append(
            (
                av - bv,
                (av if a and a.status == "unknown" else 0) - (bv if b and b.status == "unknown" else 0),
            )
        )
        weekly[_week(x)].append(x)
    pair["weekly"] = {}
    for week, batch in weekly.items():
        shared = [x for x in batch if left in x.score and right in x.score]
        pair["weekly"][week] = {
            "n": len(batch),
            "common_n": len(shared),
            "native": {
                left: _selection(batch, left_keys, left_age),
                right: _selection(batch, right_keys, right_age),
            },
            "common": {
                left: _selection(shared, left_keys, left_age),
                right: _selection(shared, right_keys, right_age),
            },
        }
    common_deltas = [
        delta
        for x, delta in zip(rows, native_robust, strict=True)
        if left in x.score and right in x.score
    ]
    require(sum(v for v, _ in common_deltas) == aa - bb, "Common cash sum differs")
    require(
        sum(v for _, v in native_robust) == pair["decomposition"]["native_open_delta_nt"],
        "Open cash sum differs",
    )
    pair["concentration"] = {
        scope: {
            "week": _contributions(population, values, _week),
            "issuer": _contributions(population, values, lambda x: x.creator),
            "launch": _contributions(population, values, lambda x: x.key),
        }
        for scope, population, values in (
            ("native", rows, native_robust),
            ("common", common, common_deltas),
        )
    }
    if left_age != right_age:
        pair["transitions_left_to_right"] = _transition(
            common, left_keys, right_keys, left_age, right_age
        )
    if all_diagnostics:
        pair["paired_delta_intervals_per_1000_nt"] = _paired_intervals(
            [(x, v) for x, (v, _) in zip(common, common_deltas, strict=True)]
        )
    return pair


def _paired_intervals(values):
    return {
        "three_days": rules._interval(values, lambda x: x.t0 // (3 * DAY)),
        "issuer": rules._interval(values, lambda x: x.creator),
    }


def _forecasts(rows):
    paired = [x for x in rows if x.period != rules.policy.WARMUP and len(x.score) == len(AGES)]
    result = {}
    for cohort, launches in (
        ("all", paired),
        ("unblocked_both", [x for x in paired if not any(x.blocked.values())]),
        ("december", [x for x in paired if x.period.startswith("dec")]),
    ):
        output = {}
        for age in (30, 60):
            output[str(age)] = {
                arm: ordinal.independent_metrics(
                    [(x.score[arm], clocks.flag(x.outcomes[age])) for x in launches]
                )
                for arm in AGES
            }
            if cohort == "all":
                output[str(age)]["paired_log_loss"] = {}
                for left, right in (("early", "minute"), ("early", "r1"), ("minute", "r1")):
                    loss = [
                        (x, ordinal.point_loss(x.score[left], y) - ordinal.point_loss(x.score[right], y))
                        for x in launches
                        for y in (clocks.flag(x.outcomes[age]),)
                    ]
                    stats = _paired_intervals(loss)
                    output[str(age)]["paired_log_loss"][f"{left}_vs_{right}"] = {
                        block: [x / 1000 for x in book["per_1000_nt"]] for block, book in stats.items()
                    }
        result[cohort] = output
    return result


def compute(plan):
    raw, reasons, expected = _read_sources(plan)
    schedules = _schedules(raw, reasons, expected)
    held = [x for x in raw if x.period != rules.policy.WARMUP]
    output = {}
    for window in WINDOWS:
        selected = {arm: mapping[window] for arm, mapping in schedules.items()}
        scope = [x for x in held if x.period.startswith("dec")] if window == "december" else held
        output[window] = {
            f"{left}_vs_{right}": _paired_window(
                scope, left, right, selected, all_diagnostics=window == "all"
            )
            for left, right in (("early", "minute"), ("early", "r1"), ("minute", "r1"))
        }
    concentration = {}
    for arm, age in AGES.items():
        picks = schedules[arm]["all"]
        played = [x for x in held if x.key in picks]
        outcomes = [x.outcomes[age] for x in played]
        contributions = [_value(q) for q in outcomes]
        deltas = [
            (v, v if q.status == "unknown" else 0) for q, v in zip(outcomes, contributions, strict=True)
        ]
        concentration[arm] = {
            "stress": {
                "week": _contributions(played, deltas, _week),
                "issuer": _contributions(played, deltas, lambda x: x.creator),
                "launch": _contributions(played, deltas, lambda x: x.key),
            },
            "hits_by_week": dict(
                Counter(_week(x) for x, q in zip(played, outcomes, strict=True) if clocks.flag(q))
            ),
            "hits_by_creator": dict(
                Counter(x.creator for x, q in zip(played, outcomes, strict=True) if clocks.flag(q))
            ),
        }
    return {
        "plan": PLAN,
        "sources": plan["pins"],
        "historical_only": True,
        "execution_allowed": False,
        "held_including_warmup": len(raw),
        "last_held_maturity_utc": iso(max(x.t0 for x in raw) + END),
        "held_support_including_warmup": {
            "both": sum(30 in x.outcomes and 60 in x.outcomes for x in raw),
            "early_only": sum(30 in x.outcomes and 60 not in x.outcomes for x in raw),
            "minute_only": sum(60 in x.outcomes and 30 not in x.outcomes for x in raw),
            "neither": sum(not x.outcomes for x in raw),
            "different_decision_utc_day": sum((x.t0 + 30) // DAY != (x.t0 + 60) // DAY for x in raw),
        },
        "post_warmup_roster": len(held),
        "forecasts_on_common_targets": _forecasts(raw),
        "native_concentration": concentration,
        "windows": output,
    }


def deliver(*, build=False):
    plan = read(BASE / "plan.json", PLAN)
    report = compute(plan)
    content = encode(report, pretty=True)
    seal = {
        "plan": PLAN,
        "code": digest(__file__),
        "report": sha256(content).hexdigest(),
        "sources": plan["pins"],
        "execution_allowed": False,
    }
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
        (BASE / "report.json").write_bytes(content)
        (BASE / "seal.json").write_bytes(encode(seal, pretty=True))
    require(
        read(BASE / "seal.json") == seal and (BASE / "report.json").read_bytes() == content,
        "Attribution replay differs",
    )
    print("seal", digest(BASE / "seal.json"))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    deliver(build=args.build)
