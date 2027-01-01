"""Fit a one-TON decision score with the magnitude of the simulated result as the weight."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from random import Random

from . import lab_legacy_policy as comparison
from . import lab_multisize_fit as fitting
from . import lab_ordinal_policy as ordinal
from . import lab_ordinal_riskcap as risk
from . import lab_policy as policy
from . import lab_policy_cash as cash
from . import trigger_net_data as data
from .core import END, HOME, TON, digest, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_signed_value"
PLAN = "8b34985d1638be97c971a23a5752e9e1d8f1e063ef701f46a587736b7ed3abc5"
PAIR = policy.COST + comparison.SURCHARGE
REFUSAL = comparison.REFUSAL
PRIMARY = "signed"
RANK_ONLY = "rank_diagnostic"
BUDGET = 50


def design():
    spec = read(BASE / "plan.json", PLAN)
    source = ordinal.design()
    code = (ordinal, comparison, policy, cash, risk, fitting, data)
    require(
        spec["ordinal_policy"] == digest(ordinal.BASE / "seal.json")
        and spec["ordinal"] == source["ordinal"]
        and spec["baseline"] == ordinal.MODEL.SEAL
        and spec["r1_cash_audit"] == source["cash_audit"]
        and spec["code"] == {m.__name__: digest(m.__file__) for m in code}
        and spec["source_labels"] == data.exit_trigger_payout.SEAL
        and spec["assumptions"]["pair"] == PAIR
        and spec["assumptions"]["refusal"] == REFUSAL
        and spec["assumptions"]["clip_win"] == spec["stake"] == TON
        and spec["maturity"] == END
        and spec["clock"] == list(ordinal.MODEL.AGE)
        and spec["cap_bps"] == ordinal.MODEL.CAP
        and spec["execution_allowed"] is False,
        "Changed signed-value assumptions or sources",
    )
    return spec


def stress(outcome):
    """Stress-only lower cash in nanoton. Keep the actual unresolved label intact."""
    return cash.totals([outcome], pair=PAIR, refusal=REFUSAL)["open_loss_nt"][0]


def fit_head(inputs, changes):
    import numpy as np
    from scipy.optimize import minimize

    n = len(inputs)
    require(n == len(changes) and n > 0, "Empty or mismatched signed training rows")
    amount = np.asarray(changes, dtype=float)
    scale = np.abs(amount).sum()
    require(scale > 0 and np.isfinite(scale), "No nonzero cash to weight")
    normalized = np.abs(amount) * (np.count_nonzero(amount) / scale)
    # The half-counts are replicated at the training mean, with zero normalized features.
    x = np.vstack([np.asarray(inputs), np.zeros((2, len(inputs[0])))])
    labels = np.r_[amount > 0, False, True]
    weights = np.r_[normalized, fitting.PSEUDO, fitting.PSEUDO]
    groups = np.zeros(n + 2, dtype=int)
    prior = float(weights[labels].sum() / weights.sum())
    params = np.r_[np.zeros(x.shape[1]), math.log(prior / (1 - prior))]
    result = minimize(
        fitting.objective,
        params,
        args=(x, labels, weights, groups),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-7},
    )
    require(
        result.success and np.isfinite(result.x).all() and max(abs(result.jac)) < 0.01,
        "Weighted fit did not converge",
    )
    return {
        "prior": prior,
        "beta": result.x[:-1].tolist(),
        "intercept": [float(result.x[-1])],
        "total_absolute_nt": sum(abs(x) for x in changes),
        "positive_weight_nt": sum(max(0, x) for x in changes),
        "n_positive": sum(x > 0 for x in changes),
    }


def replay(rows, labels, saved):
    held = {r.key: r for r in rows}
    fitted, scores = {}, {}
    archive = data.archive()
    for period, cutoff, train, test in data.rd.folds(archive):
        meta, active = data.prepare(train, cutoff)
        changes = [min(TON, stress(labels[r["key"]].outcome)) for r in active]
        model = {
            k: meta[k] for k in ("inputs", "cutoff", "latest", "n", "n_active", "center", "scale")
        }
        model["targets"] = sha256(encode(changes)).hexdigest()
        if saved is None:
            head = fit_head([fitting.normalize(r, meta) for r in active], changes)
        else:
            head = saved[period]["head"]
        model["head"] = head
        fitted[period] = model
        require(
            model["latest"] <= cutoff
            and (saved is None or saved[period] == model)
            and head["total_absolute_nt"] == sum(map(abs, changes))
            and head["positive_weight_nt"] == sum(max(v, 0) for v in changes),
            "Different training rows, labels or clock",
        )
        for item in test:
            ref = held.pop(item["key"])
            require(
                ref.time == item["t0"] >= cutoff
                and ref.blocked == item["obs"]["blocked"]
                and ref.period == period
                and ref.outcome == item["target"][0]
                and (ref.low, ref.high) == item["bounds"],
                "Historical payout or membership changed",
            )
            p = 0.0 if ref.blocked else fitting.one_score(head, fitting.normalize(item, meta), 0)
            require(math.isfinite(p) and 0 <= p <= 1, "Invalid signed score")
            scores[ref.key] = p
    require(not held and len(scores) == len(rows) == 9886, "Missing out-of-time rows")
    require(
        "final" in fitted and (saved is None or fitted == saved), "Missing or extra fitted weights"
    )
    return fitted, scores


def rank(rows, predicted, signed):
    original = comparison.rankings(rows, {k: (v[0], v[3]) for k, v in predicted.items()}, 2)
    ranking = {name: original[k] for name, k in zip(ordinal.ARMS, comparison.METHODS, strict=True)}
    both = comparison.rankings(rows, {k: (v, v) for k, v in signed.items()}, 2)
    slots = both[comparison.METHODS[0]]
    ranking[PRIMARY] = [replace(x, floor=x.score > 0.5, above_cutoff=True) for x in slots]
    ranking[RANK_ONLY] = [replace(x, floor=True) for x in slots]
    ranking["abstain"] = [replace(x, floor=False, above_cutoff=False) for x in slots]
    return ranking


def quality(rows, scores, models, labels):
    active = [r for r in rows if not r.blocked]
    changes = [stress(labels[r.key].outcome) for r in active]
    total = sum(map(abs, changes))
    result = {"n": len(active), "positive": sum(v > 0 for v in changes), "total_absolute_nt": total}
    for name in ("training_marginal", PRIMARY):
        ps = [
            scores[r.key] if name == PRIMARY else models[r.period]["head"]["prior"] for r in active
        ]
        result[name] = {
            "magnitude_log_loss": math.fsum(
                abs(v) * ordinal.point_loss(p, int(v > 0)) for p, v in zip(ps, changes, strict=True)
            )
            / total
            if total
            else None,
            "magnitude_brier": math.fsum(
                abs(v) * (p - int(v > 0)) ** 2 for p, v in zip(ps, changes, strict=True)
            )
            / total
            if total
            else None,
            "up20_ranking_ap": ordinal.independent_metrics(
                [(p, r.actual[2]) for r, p in zip(active, ps, strict=True)]
            )["ap"]
            if active
            else None,
        }
    return result


def group_uncertainty(choices, labels, grouper):
    totals = defaultdict(lambda: [0, 0])
    for key, choice in choices.items():
        bucket = totals[grouper(choice.ranked)]
        bucket[0] += 1
        if choice.attempted:
            bucket[1] += stress(labels[key].outcome)
    blocks = [totals[k] for k in sorted(totals)]
    total = sum(value for _, value in blocks)
    rng = Random(29122026)
    draws = []
    for _ in range(2000):
        batch = rng.choices(blocks, k=len(blocks))
        draws.append(1000 * sum(y for _, y in batch) / sum(n for n, _ in batch))
    draws.sort()
    return {
        "groups": len(blocks),
        "n": len(choices),
        "value_nt": total,
        "without_best_group_nt": total - max(y for _, y in blocks),
        "per_1000_nt": [draws[49], draws[1949]],
    }


def robust(choices, labels):
    by = {
        "three_days": group_uncertainty(choices, labels, lambda x: x.day // (3 * policy.DAY)),
        "issuer": group_uncertainty(choices, labels, lambda x: x.row.issuer),
    }
    cash_by_day = defaultdict(int)
    by_launch = []
    for key, c in choices.items():
        value = stress(labels[key].outcome) if c.attempted else 0
        by_launch.append(value)
        cash_by_day[c.ranked.day] += value
    total = sum(by_launch)
    require(all(v["value_nt"] == total for v in by.values()), "Bootstrap population differs")
    return {
        "series": by,
        "without_best_launch_nt": total - max(by_launch),
        "without_best_day_nt": total - max(cash_by_day.values()),
    }


def decisions(ranked, labels):
    whole = policy.schedule(ranked)
    fixed = policy.schedule(ranked, max_attempts=BUDGET)
    delayed = policy.schedule(ranked, release_age=END, stop_unknown=True)
    windows = {
        "all": whole,
        "first_50": fixed,
        "strict_slot": delayed,
        "december": {k: v for k, v in whole.items() if v.ranked.row.period.startswith("dec")},
    }
    result = {}
    for name, run in windows.items():
        report = risk.summary(run, labels)
        result[name] = {**report["details"], "lower_cash_path": report["lower_cash_path"]}
    result["filled_attempt_budget"] = result["first_50"]["attempts"] == BUDGET
    return result, whole


def checks(candidate, blocks):
    def lower(tag):
        return candidate[tag]["by_cost"]["extra_pair_cost"]["open_loss_nt"][0]

    return {
        "support": candidate["all"]["attempts"] >= BUDGET,
        "positive_stress": lower("all") > 0,
        "issuer_and_time": all(v["per_1000_nt"][0] > 0 for v in blocks["series"].values()),
        "robust_after_exclusion": min(
            blocks["without_best_launch_nt"],
            blocks["without_best_day_nt"],
            blocks["series"]["issuer"]["without_best_group_nt"],
        )
        > 0,
        "december": candidate["december"]["attempts"] > 0 and lower("december") >= 0,
        "delayed": lower("strict_slot") > 0,
    }


def ledger(rows, scores, fitted, arms, records):
    buf = io.StringIO(newline="")
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(
        [
            "key",
            "t0",
            "creator",
            "period",
            "cutoff",
            "latest",
            "blocked",
            "score",
            "stress_nt",
            *arms,
        ]
    )
    for r in rows:
        meta = fitted[r.period]
        out.writerow(
            [
                r.key,
                r.time,
                r.issuer,
                r.period,
                meta["cutoff"],
                meta["latest"],
                int(r.blocked),
                scores[r.key],
                stress(records[r.key].outcome),
                *(a[r.key].reason if r.key in a else "warmup" for a in arms.values()),
            ]
        )
    return buf.getvalue().encode()


def evaluate(spec, saved=None):
    rows = policy.benchmark.archive()
    records = {r.key: r for r in data.exit_trigger_payout.rows() if r.outcome.allowed}
    require(
        len(records) == 14315 and cash.connect(rows) == {r.key: records[r.key] for r in rows},
        "Unexpected entry or payout labels",
    )
    predictions = ordinal.aligned(rows, ordinal.design())[0]
    fitted, scores = replay(rows, records, saved)
    schedules = rank(rows, predictions, scores)
    runs, ledgers = {}, {}
    for tag, ranked in schedules.items():
        runs[tag], ledgers[tag] = decisions(ranked, records)
    src = read(ordinal.BASE / "seal.json", spec["ordinal_policy"])
    old = read(ordinal.BASE / "report.json", src["report"])["cash_policy"]["2pct"]
    for tag in ordinal.ARMS:
        for mode, name in (("all", "uncapped"), ("first_50", "attempts_after_budget")):
            current = runs[tag][mode]
            require(
                old[name][tag] == {k: current[k] for k in old[name][tag]}, "Changed control policy"
            )
    require(runs["abstain"]["all"]["attempts"] == 0, "Nonempty idle policy")
    blocks = robust(ledgers[PRIMARY], records)
    gate = checks(runs[PRIMARY], blocks)
    report = {
        "plan": PLAN,
        "execution_allowed": False,
        "conditional_only": True,
        "historical_only": True,
        "n": len(rows),
        "scoring": quality(rows, scores, fitted, records),
        "by_period": {
            p: quality([r for r in rows if r.period == p], scores, fitted, records)
            for p in fitted
            if p != "final"
        },
        "decisions": runs,
        "sensitivity": blocks,
        "checks": gate,
        "passed_historical": all(gate.values()),
    }
    return report, fitted, ledger(rows, scores, fitted, ledgers, records)


def deliver(*, build=False, retrain=False):
    spec = design()
    destination = BASE / "seal.json"
    old = None if build else read(destination)
    saved = None if build or retrain else read(BASE / "fits.json", old["fits"])
    if saved is None:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            report, fits, tape = evaluate(spec)
    else:
        report, fits, tape = evaluate(spec, saved)
    payload = {
        "report": encode(report, pretty=True),
        "fits": encode(fits, pretty=True),
        "scores": tape,
    }
    seal = dict(
        plan=PLAN,
        execution_allowed=False,
        code=digest(__file__),
        **{k: sha256(v).hexdigest() for k, v in payload.items()},
    )
    if build:
        from ton_ml_window import save

        require(not destination.exists(), "Already sealed")
        save(BASE / "report.json", payload["report"])
        save(BASE / "fits.json", payload["fits"])
        save(BASE / "scores.csv.gz", gzip.compress(tape, mtime=0))
        save(destination, encode(seal, pretty=True))
    require(
        read(destination) == seal
        and read(BASE / "report.json", seal["report"]) == report
        and read(BASE / "fits.json", seal["fits"]) == fits
        and unzip(BASE / "scores.csv.gz", 8_000_000) == tape,
        "Signed-value forecast replay changed",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("build", "verify", "retrain"):
        action.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    result = deliver(build=args.build, retrain=args.retrain)
    print("seal", digest(BASE / "seal.json"))
    for name, run in result["decisions"].items():
        stats = run["all"]
        print(
            name,
            stats["attempts"],
            stats["hits"],
            stats["unknown"],
            stats["by_cost"]["extra_pair_cost"]["open_loss_nt"],
        )
    print(result["checks"])


if __name__ == "__main__":
    main()
