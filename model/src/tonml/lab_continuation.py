"""Separate a positive lower payout from the continuation to +20 percent on TON."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from collections import defaultdict
from hashlib import sha256
from random import Random

from . import lab_signed_value as s
from .core import HOME, END, TON, digest, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_continuation"
PLAN = "5c0c50fd8cee7d5453e8cf894cc683686f0ec470cfacb03f1dcde6b3a3a2676a"
ARMS = (*s.ordinal.ARMS, "direct", "gain_then_20")
REFERENCE, CANDIDATE = ARMS[1], ARMS[-1]
HEADS = ("any_gain", "continuation", "direct")
META = ("inputs", "cutoff", "latest", "n", "n_active", "center", "scale")
JULY = "2026-07-25"


def design():
    spec = read(BASE / "plan.json", PLAN)
    sources = (s, s.ordinal, s.fitting, s.data, s.policy, s.comparison)
    require(
        spec["code"] == {m.__name__: digest(m.__file__) for m in sources}
        and spec["ordinal"] == s.design()["ordinal"]
        and spec["baseline"] == s.ordinal.MODEL.SEAL
        and spec["labels"] == s.data.exit_trigger_payout.SEAL
        and spec["fit"]["c"] == s.fitting.C
        and spec["fit"]["pseudo"] == s.fitting.PSEUDO
        and tuple(spec["fit"]["heads"]) == HEADS
        and (*spec["controls"], spec["candidate"]) == ARMS
        and spec["maturity"] == END
        and spec["stake"] == TON
        and spec["cap_bps"] == s.ordinal.MODEL.CAP
        and spec["historical_only"] is True
        and spec["execution_allowed"] is False,
        "Unexpected continuation study",
    )
    return spec


def targets(bounds):
    low, high = bounds
    require(
        (low is None and high is None) or (type(low) is int and type(high) is int and low <= high),
        "Invalid payout interval",
    )
    win = int(low is not None and low > 0)
    hit = int(low is not None and 5 * low >= TON)
    return win, (hit if win else None), hit


def cases(active):
    groups = {name: [] for name in HEADS}
    for i, item in enumerate(active):
        labels = targets(item["bounds"])
        ref = s.data.v.MATRIX[item["target"][0]]
        require(
            not item["obs"]["blocked"] and (labels[0], labels[2]) == (ref[0], ref[2]),
            "Invalid active row or label mismatch",
        )
        for group, y in zip(groups.values(), labels, strict=True):
            if y is not None:
                group.append((i, y))
    require(
        groups["continuation"]
        and len(groups["continuation"]) == sum(y for _, y in groups["any_gain"])
        and sum(y for _, y in groups["continuation"]) == sum(y for _, y in groups["direct"]),
        "Threshold implications violated",
    )
    return groups


def fit(active, meta, saved=None):
    groups = cases(active)
    if saved is None:
        import numpy as np

        x = np.asarray([s.fitting.normalize(item, meta) for item in active])
        heads = {name: s.fitting.optimize(x, [points], 1.0) for name, points in groups.items()}
    else:
        heads = saved["heads"]
    model = {k: meta[k] for k in META}
    model.update(heads=heads, counts={k: [len(g), sum(y for _, y in g)] for k, g in groups.items()})
    require(
        model["latest"] <= model["cutoff"]
        and model["n_active"] == len(active)
        and (saved is None or saved == model)
        and set(heads) == set(HEADS)
        and all(
            len(h["beta"]) == len(model["scale"]) == s.data.m.D
            and len(h["intercept"]) == 1
            and h["gradient"] < 0.01
            and all(math.isfinite(b) for b in h["beta"] + h["intercept"])
            for h in heads.values()
        ),
        "Invalid weights or changed training sample",
    )
    return model


def project(row, model):
    if row["obs"]["blocked"]:
        return 0.0, None, 0.0, 0.0
    values = s.fitting.normalize(row, model)
    gain, conditional, direct = (
        s.fitting.one_score(model["heads"][name], values, 0) for name in HEADS
    )
    p = gain * conditional
    require(
        0 <= p <= gain <= 1 and 0 <= conditional <= 1 and 0 <= direct <= 1, "Invalid prediction"
    )
    return gain, conditional, direct, p


def replay(rows, anchors, saved):
    archive = s.data.archive()
    held = {r.key: r for r in rows}
    fits, scores, extra = {}, {}, {}
    for period, cutoff, train, test in s.data.rd.folds(archive):
        meta, active = s.data.prepare(train, cutoff)
        model = fits[period] = fit(active, meta, saved[period] if saved is not None else None)
        for item in test:
            r = held.pop(item["key"])
            require(
                r.time == item["t0"] >= cutoff
                and r.period == period
                and r.blocked == item["obs"]["blocked"]
                and (r.low, r.high) == item["bounds"]
                and r.actual[2] == targets(item["bounds"])[-1],
                "Held row mismatch",
            )
            gain, continuation, direct, value = project(item, model)
            ps = anchors[r.key]
            scores[r.key] = {k: p for k, p in zip(ARMS, (ps[0], ps[3], direct, value), strict=True)}
            extra[r.key] = (gain, continuation)
    require(
        not held
        and "final" in fits
        and len(fits) == 8
        and fits["final"]["n"] == 14315
        and (saved is None or fits == saved)
        and len(scores) == len(rows) == 9886,
        "Unexpected calendar or missing projections",
    )
    return fits, scores, extra


def paired(rows, scores, control, candidate, spec, group):
    grouped = defaultdict(list)
    for r in rows:
        p = scores[r.key]
        y = r.actual[2]
        grouped[group(r)].append(
            s.ordinal.point_loss(p[candidate], y) - s.ordinal.point_loss(p[control], y)
        )
    blocks = [(len(grouped[k]), math.fsum(grouped[k])) for k in sorted(grouped)]
    rng = Random(spec["seed"])
    draws = []
    for _ in range(spec["draws"]):
        batch = rng.choices(blocks, k=len(blocks))
        draws.append(math.fsum(loss for _, loss in batch) / sum(n for n, _ in batch))
    draws.sort()
    return {
        "groups": len(blocks),
        "delta": math.fsum(v for _, v in blocks) / len(rows),
        "ci95": [
            draws[math.ceil(0.025 * len(draws)) - 1],
            draws[math.ceil(0.975 * len(draws)) - 1],
        ],
    }


def statistics(rows, scores, arms, candidate, reference, bootstrap):
    def metrics(subset):
        return {
            arm: s.ordinal.independent_metrics([(scores[r.key][arm], r.actual[2]) for r in subset])
            for arm in arms
        }

    periods = {
        tag: metrics([r for r in rows if r.period == tag])
        for tag in sorted({r.period for r in rows})
    }
    require(JULY in periods, "Missing regime holdout")
    result = {
        "overall": metrics(rows),
        "december": metrics([r for r in rows if r.period.startswith("dec")]),
        "other_than_jul25": metrics([r for r in rows if r.period != JULY]),
        "periods": periods,
        "intervals": {
            "utc3d": paired(
                rows, scores, reference, candidate, bootstrap, lambda r: r.time // (3 * 86400)
            ),
            "creator": paired(rows, scores, reference, candidate, bootstrap, lambda r: r.issuer),
        },
    }
    checks = {}
    all_rows = result["overall"]
    for k in arms:
        if k != candidate:
            checks[k] = (
                all_rows[candidate]["log_loss"] < all_rows[k]["log_loss"]
                and all_rows[candidate]["brier"] < all_rows[k]["brier"]
                and all_rows[candidate]["ap"] >= all_rows[k]["ap"]
            )
    for scope in ("december", "other_than_jul25"):
        a, b = result[scope][candidate], result[scope][reference]
        checks[scope] = (
            abs(a["expected"] - a["positive"]) < abs(b["expected"] - b["positive"])
            and a["log_loss"] < b["log_loss"]
        )
    checks["paired"] = all(v["ci95"][1] < 0 for v in result["intervals"].values())
    return result, checks


def economic(rows, scores, arms, candidate):
    labels = s.cash.connect(rows)
    decisions = {}
    for arm in arms:
        ranks = s.comparison.rankings(rows, {key: (p[arm], p[arm]) for key, p in scores.items()}, 2)
        decisions[arm] = s.decisions(ranks[s.comparison.METHODS[0]], labels)[0]
    control, run = decisions["R1"]["all"], decisions[candidate]
    checks = {
        "attempts": run["all"]["attempts"] >= s.BUDGET,
        "unknown": run["all"]["unknown"] <= control["unknown"],
        "severe": run["all"]["severe"] <= control["severe"],
        "cash": all(
            run[k]["by_cost"]["extra_pair_cost"]["open_loss_nt"][0] > 0 for k in ("all", "december")
        ),
    }
    return decisions, checks


def evaluate(spec, saved=None):
    rows = s.policy.benchmark.archive()
    anchors = s.ordinal.aligned(rows, s.ordinal.design())[0]
    fits, scores, extra = replay(rows, anchors, saved)
    metrics, checks = statistics(rows, scores, ARMS, CANDIDATE, REFERENCE, spec["bootstrap"])
    decisions, econ = economic(rows, scores, ARMS, CANDIDATE)
    buf = io.StringIO(newline="")
    emit = csv.writer(buf, lineterminator="\n").writerow
    emit(
        [
            "key",
            "t0",
            "period",
            "creator",
            "latest",
            "cutoff",
            "blocked",
            "actual",
            "p_gain",
            "p_conditional",
            *ARMS,
        ]
    )
    for r in rows:
        model = fits[r.period]
        emit(
            [
                r.key,
                r.time,
                r.period,
                r.issuer,
                model["latest"],
                model["cutoff"],
                int(r.blocked),
                r.actual[2],
                *extra[r.key],
                *(scores[r.key][a] for a in ARMS),
            ]
        )
    return (
        {
            "plan": PLAN,
            "execution_allowed": False,
            "historical_only": True,
            "checks": checks,
            "economic_checks": econ,
            "passed_forecast": all(checks.values()),
            "passed_historical": all(checks.values()) and all(econ.values()),
            "metrics": metrics,
            "decisions": decisions,
        },
        fits,
        buf.getvalue().encode(),
    )


def deliver(*, build=False, retrain=False):
    spec = design()
    dest = BASE / "seal.json"
    old = None if build else read(dest)
    stored = None if build or retrain else read(BASE / "fits.json", old["fits"])
    report, fits, tape = evaluate(spec, stored)
    payload = {
        "report": encode(report, pretty=True),
        "fits": encode(fits, pretty=True),
        "scores": tape,
    }
    seal = {
        "plan": PLAN,
        "code": digest(__file__),
        "execution_allowed": False,
        **{k: sha256(v).hexdigest() for k, v in payload.items()},
    }
    if build:
        from ton_ml_window import save

        require(not dest.exists(), "Already sealed")
        save(BASE / "report.json", payload["report"])
        save(BASE / "fits.json", payload["fits"])
        save(BASE / "scores.csv.gz", gzip.compress(tape, mtime=0))
        save(dest, encode(seal, pretty=True))
    require(
        read(dest) == seal
        and read(BASE / "fits.json", seal["fits"]) == fits
        and read(BASE / "report.json", seal["report"]) == report
        and unzip(BASE / "scores.csv.gz", 8_000_000) == tape,
        "Changed continuation forecasts",
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("build", "verify", "retrain"):
        mode.add_argument("--" + action, action="store_true")
    args = cli.parse_args()
    res = deliver(build=args.build, retrain=args.retrain)
    print("seal", digest(BASE / "seal.json"))
    for name in ARMS:
        activity = res["decisions"][name]["all"]
        print(
            name,
            res["metrics"]["overall"][name],
            activity["attempts"],
            activity["hits"],
            activity["by_cost"]["extra_pair_cost"]["open_loss_nt"],
        )
    print(res["checks"], res["economic_checks"])
