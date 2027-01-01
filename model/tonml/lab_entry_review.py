"""Evaluate short and minute forecasts under the same predefined post-entry schedule."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

from . import lab_early_policy as policy
from . import lab_entry_model as m
from .core import encode, require

AGES = ("30", "60")
LAWS = ("conditional", "ordinary")
VERSION = "c1a05fc88852e6b245277aefeeba961632b4eee0450b0e800daefacffdf6faf0"


def predict(prefix, kit):
    forecasts = {str(age): m.forecast(prefix, kit, age) for age in m.AGE}
    short, long = (forecasts[a] for a in AGES)
    require(
        short["jetton"] == long["jetton"]
        and short["t0"] == long["t0"]
        and all(
            record["version"] == VERSION
            and record["execution_allowed"] is False
            and record["delivery_verified"] is False
            for record in forecasts.values()
        ),
        "Inconsistent master or version",
    )
    return {
        "jetton": long["jetton"],
        "t0": long["t0"],
        "creator": m.people.people.tag(prefix["launch"]["request_sender"].upper()),
        "minute_sha256": sha256(encode(prefix)).hexdigest(),
        "forecasts": forecasts,
    }


def join(predictions, observations):
    """Attach the verified payout paths only after all predictions have been made."""
    indexed = {row["jetton"]: row for row in observations}
    require(
        len(indexed) == len(observations) == len(predictions),
        "Mismatched or repeated archive observations",
    )
    tape = []
    for pred in predictions:
        master = pred["jetton"]
        require(master in indexed, "No outcome for this exact jetton")
        actual = indexed.pop(master)
        require(pred["t0"] == actual["t0"], "Unmatched activation second")
        labels = {}
        for age in AGES:
            forecast = pred["forecasts"][age]
            labels[age] = {}
            for law in LAWS:
                trial = getattr(actual[age], law)
                y = trial.outcome
                require(
                    y.allowed == (forecast["status"] != "unavailable"),
                    "Inconsistent quote availability",
                )
                if y.allowed:
                    require(
                        trial.early.blocked == (forecast["status"] == "blocked")
                        and trial.early.visible == forecast["visible_now"]
                        and trial.early.blocked == trial.late.blocked
                        and trial.early.visible == trial.late.visible,
                        "Mismatch in prior market state",
                    )
                    policy.cash.endpoints(y)
                labels[age][law] = y._asdict()
        tape.append({**pred, "observations": labels})
    require(not indexed, "Unpaired outcomes")
    return tape


def table(rows, age, law):
    require(age in AGES and law in LAWS, "Unknown label specification")
    candidates = []
    forecasts = {"market": [], "participant": []}
    skipped = Counter()
    for r in rows:
        prediction = r["forecasts"][age]
        q = policy.Result(**r["observations"][age][law])
        require(
            prediction["version"] == VERSION
            and prediction["age"] == int(age)
            and prediction["execution_allowed"] is False
            and prediction["t0"] == r["t0"]
            and prediction["jetton"] == r["jetton"]
            and (prediction["status"] == "unavailable") == (not q.allowed),
            "Incompatible forecast",
        )
        if not q.allowed:
            skipped["no_quote"] += 1
            continue
        hit = policy.cash.endpoints(q)[2]
        forecast = prediction["market_probabilities"]["up20_low"]
        blocked = prediction["status"] == "blocked"
        require(not blocked or (forecast == 0 and hit == 0), "Blocked positive prediction")
        forecasts["market"].append((forecast, hit))
        if blocked:
            skipped["blocked"] += 1
            other = signed = 0.0
        elif prediction["history_status"] == "ok":
            other = prediction["participant_probabilities"]["up20_low"]
            signed = prediction["positive_cash_weight_share"]
        else:
            skipped["no_history"] += 1
            continue
        require(prediction["raw_mark_before_limits"] is (signed > 0.5), "Changed cash threshold")
        forecasts["participant"].append((other, hit))
        candidates.append(
            {
                "key": sha256(r["jetton"].encode()).hexdigest(),
                "t0": r["t0"],
                "period": "forward",
                "creator": r["creator"],
                "outcome": q,
                "score": signed,
                "blocked": blocked,
            }
        )

    launches = policy._launches(candidates, int(age))
    schedule = policy._schedule(launches, policy._marks(launches, "signed"), strict=True)
    decision = policy._summary(schedule, policy._sensitivity(schedule))
    marks = [c.launch.key for c in schedule if c.attempted]
    outcomes = [x.outcome for x in launches]
    return {
        "n": len(rows),
        "skipped": dict(skipped),
        "scores": {
            tag: policy.signed.ordinal.independent_metrics(pairs) if pairs else None
            for tag, pairs in forecasts.items()
        },
        "strict_signed": decision,
        "attempted_keys": marks,
        "participant_status": dict(Counter(y.status for y in outcomes)),
    }


def report(tape):
    require(len(tape) == len({r["jetton"] for r in tape}), "Repeated launch across windows")
    common = [
        r for r in tape if all(r["forecasts"][age]["status"] != "unavailable" for age in AGES)
    ]
    result = {
        "n": len(tape),
        "paired_quotes": len(common),
        "version": VERSION,
        "execution_allowed": False,
        "delivery_verified": False,
    }
    for law in LAWS:
        result[law] = {age: table(tape, age, law) for age in AGES}
        result[law]["paired_scores"] = {age: table(common, age, law)["scores"] for age in AGES}
        result[law]["joint_hits"] = dict(
            Counter(
                "".join(
                    str(policy.cash.endpoints(policy.Result(**r["observations"][age][law]))[2])
                    for age in AGES
                )
                for r in common
            )
        )
    return result
