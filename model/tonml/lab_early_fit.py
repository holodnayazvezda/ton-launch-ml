"""Fit and score matched 30s and 60s TON networks with independently simulated decisions."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from . import lab_continuation as metrics
from . import lab_early_clock as clocks
from . import lab_early_features as features
from . import lab_early_policy as policy
from . import lab_signed_value as signed
from . import trigger_net as net
from .core import END, HOME, ROOT, TON, digest, encode, read, require, utc
from .price_assess import unzip

BASE = HOME / "lab_early_fit"
PLAN = "d77a9bbc3ecb9c6a932c519f8870351bb851a73c57e38c6e6178ec3c549d0df3"
FEATURES = "b621064b05aab67cb0f93169f625c753b5a56a61dee38b4f69bcbcd4589f1c9f"
POLICY = "95f4814b863c307164afae62b321bb6fd92c94688f9ab1e69656f29accb4ad3b"
LABELS = "ca171026719bd855f4d922d84cf0f66ccea6ef132edae47a1de7323aefe9020b"
AGES = (30, 60)
MODES = ("marginal", "linear", "network")
ZEROES = (0.0,) * (net.D - len(features.COLUMNS))


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["label_plan"] == clocks.PLAN
        and spec["features_plan"] == features.PLAN
        and spec["schedule"] == [list(clocks.EARLY), list(clocks.ORIGINAL)]
        and spec["params"] == net.design()["params"]
        and spec["cutoff"] == net.pn.domain.FINAL
        and spec["fitcode"] == digest(ROOT / "tonml/trigger_net_fit.py")
        and spec["signed"] == digest(signed.BASE / "seal.json")
        and digest(policy.__file__) == POLICY
        and spec["code"][signed.fitting.__name__] == digest(signed.fitting.__file__)
        and spec["code"][metrics.__name__] == digest(metrics.__file__)
        and spec["code"][signed.__name__] == digest(signed.__file__)
        and features.COLUMNS == tuple(net.COLUMNS[:40])
        and len(ZEROES) == 16
        and not spec["execution_allowed"]
        and spec["historical_only"],
        "Changed matched-clock design",
    )
    return spec


def periods():
    calendar = {start: utc(start) for _, start, _ in clocks.rd.ORDERS}
    calendar.update(
        {
            tag: utc(day)
            for tag, day in zip(
                clocks.rd.SPLITS, ("2026-10-01", "2026-12-13", "2026-12-24"), strict=True
            )
        }
    )
    require(len(calendar) == 7, "Missing historical fold")
    return {**calendar, "final": net.pn.domain.FINAL}


@dataclass(frozen=True)
class Case:
    key: str
    time: int
    period: str | None
    issuer: str
    obs: dict
    outcome: clocks.ep.e.Result
    responses: tuple[int, int, int]

    @property
    def actual(self):
        return net.v.MATRIX[self.responses[0]]


def cases(table, observed, age):
    result = []
    require(age in AGES and len(table) == len(observed) == clocks.N, "Incomplete roster")
    for item in table:
        evidence = clocks.trial(item, age)
        minute = observed[item["key"]]
        obs = minute[str(age)]
        require(
            item["t0"] == minute["t0"] and (obs is not None) == evidence.outcome.allowed,
            "Quote coverage changed",
        )
        if obs is None:
            continue
        targets = tuple(
            net.v.label({"status": q.status, "low_nt": q.low, "high_nt": q.high}) for q in evidence
        )
        require(
            obs["blocked"] == evidence.early.blocked == evidence.late.blocked
            and obs["visible"] == evidence.late.visible == evidence.early.visible
            and (not obs["blocked"] or all(y in (0, 1) for y in targets))
            and clocks.flag(evidence.outcome) == net.v.MATRIX[targets[0]][2],
            "Impossible trade or wrong quote",
        )
        result.append(
            Case(
                item["key"],
                item["t0"],
                item["period"],
                item["creator"],
                obs,
                evidence.outcome,
                targets,
            )
        )
    require(len(result) == len({r.key for r in result}), "Duplicate launch")
    return result


def normalized(obs, meta):
    require(len(obs["raw"]) == 40 and not obs["blocked"], "Expected active market observation")
    return net.v.r.normalize(tuple(obs["raw"]) + ZEROES, meta["center"], meta["scale"])


def forecast(obs, model):
    """Reward sign is a cash-weight share and not one of the probability estimates."""
    if obs["blocked"]:
        return {"marginal": 0.0, "linear": 0.0, "network": 0.0, "signed": 0.0}
    meta = model["meta"]
    z = normalized(obs, meta)
    members = [net.joint("tree", net.raw("tree", z, t)) for t in model["nets"]]
    require(len(members) == len(net.SEEDS), "Missing member")
    dist = net.v.valid([math.fsum(v) / len(members) for v in zip(*members, strict=True)])
    probabilities = {
        "marginal": meta["marginal"],
        "linear": signed.fitting.one_score(model["linear"], z, 0),
        "network": net.v.summarize(dist)["up20_low"],
        "signed": signed.fitting.one_score(model["signed"], z, 0),
    }
    require(
        all(math.isfinite(v) and 0 <= v <= 1 for v in probabilities.values()),
        "Invalid cash share or hit probability",
    )
    return probabilities


def fit(history, age, cutoff, opts, saved):
    active = [r for r in history if not r.obs["blocked"]]
    require(active and all(r.time + END <= cutoff for r in history), "Immature training data")
    center, scale = net.pn.domain.normalize([tuple(r.obs["raw"]) + ZEROES for r in active])
    hits = sum(r.actual[2] for r in active)
    training = sha256()
    amounts = []
    for r in active:
        cash = min(TON, signed.stress(r.outcome))
        amounts.append(cash)
        training.update(encode([r.key, r.time, r.obs["raw"], r.responses, cash]))
    meta = {
        "age": age,
        "cutoff": cutoff,
        "latest": max(r.time + END for r in history),
        "train_n": len(history),
        "n_active": len(active),
        "hits": hits,
        "inputs": training.hexdigest(),
        "marginal": (hits + 0.5) / (len(active) + 1.0),
        "center": center,
        "scale": scale,
        "execution_allowed": False,
    }
    if saved is not None:
        require(
            saved["meta"] == meta and [w["seed"] for w in saved["nets"]] == list(net.SEEDS),
            "Training set, periods, or labels changed",
        )
        return saved
    import numpy as np

    from . import trigger_net_fit as learn

    x = np.array([normalized(r.obs, meta) for r in active])
    y = np.asarray([r.responses for r in active], dtype=np.int64)
    require(
        x.shape == (len(active), net.D) and np.isfinite(x).all() and (x[:, 40:] == 0).all(),
        "Missing or post-prefix inputs",
    )
    direct = signed.fitting.optimize(x, [[(i, r.actual[2]) for i, r in enumerate(active)]], 1.0)
    nonlinear = [learn.fit(x, y, "tree", seed, opts)[0] for seed in net.SEEDS]
    return {
        "meta": meta,
        "nets": nonlinear,
        "linear": direct,
        "signed": signed.fit_head(x, amounts),
    }


def replay(rows, age, opts, saved):
    fits, scores = {}, {}
    for period, cutoff in periods().items():
        history = [r for r in rows if r.time + END <= cutoff]
        test = [r for r in rows if r.period == period]
        require(
            (not test) == (period == "final") and all(r.time >= cutoff for r in test),
            "Bad fold start",
        )
        fitted = fit(history, age, cutoff, opts, saved[period] if saved is not None else None)
        fits[period] = fitted
        for r in test:
            require(r.key not in scores, "Repeated test launch")
            scores[r.key] = forecast(r.obs, fitted)
        if saved is None:
            import numpy as np

            from . import trigger_net_fit as learn

            sample = [r for r in (test if test else history) if not r.obs["blocked"]]
            sample = sample[:: max(1, len(sample) // 150)]
            batch = np.asarray([normalized(r.obs, fitted["meta"]) for r in sample])
            dist = np.mean([learn.estimate("tree", w, batch) for w in fitted["nets"]], axis=0)
            derived = dist @ np.asarray([v[2] for v in net.v.MATRIX])
            check = np.asarray([forecast(r.obs, fitted)["network"] for r in sample])
            require(np.max(np.abs(derived - check)) < 2e-12, "Batch and exported models disagree")
            print("Fitted", age, period, len(history), len(test), flush=True)
    require(
        len(scores) == sum(r.period is not None for r in rows)
        and (saved is None or saved.keys() == fits.keys()),
        "Incomplete held records",
    )
    return scores, fits


def evaluation(rows, age, values, parameters, out, spec):
    held = [r for r in rows if r.key in values]
    active = [r for r in held if not r.obs["blocked"]]
    all_stats, _ = metrics.statistics(held, values, MODES, "network", "marginal", spec["bootstrap"])
    allowed_stats, _ = metrics.statistics(
        active, values, MODES, "network", "marginal", spec["bootstrap"]
    )
    decisions = {}
    choices = {}
    for tag, mode in (
        ("network", "growth"),
        ("linear", "growth"),
        ("signed", "signed"),
        ("signed_rank", "rank"),
    ):
        scores = [
            {
                "key": r.key,
                "t0": r.time,
                "creator": r.issuer,
                "period": r.period,
                "outcome": r.outcome,
                "score": values[r.key]["signed" if tag == "signed_rank" else tag],
                "blocked": r.obs["blocked"],
            }
            for r in held
        ]
        decisions[tag], choices[tag] = policy.evaluate(scores, age, mode)
    for r in held:
        p = values[r.key]
        meta = parameters[r.period]["meta"]
        out(
            [
                age,
                r.key,
                r.time,
                r.issuer,
                r.period,
                meta["cutoff"],
                meta["latest"],
                int(r.obs["blocked"]),
                r.actual[2],
                r.outcome.status,
                r.outcome.low,
                r.outcome.high,
                signed.stress(r.outcome),
                *(p[k] for k in (*MODES, "signed")),
                *(v[r.key] for v in choices.values()),
            ]
        )
    main = all_stats["overall"]["network"]
    base = all_stats["overall"]["marginal"]
    checks = {
        "log_loss": main["log_loss"] < base["log_loss"],
        "brier": main["brier"] < base["brier"],
        "ap": main["ap"] is not None and main["ap"] > main["positive"] / main["n"],
        "paired": all(x["ci95"][1] < 0 for x in all_stats["intervals"].values()),
        "december": all_stats["december"]["network"]["log_loss"]
        <= all_stats["december"]["marginal"]["log_loss"],
    }
    lead = Counter(r.issuer for r in held if r.actual[2])
    return {
        "metrics": all_stats,
        "unblocked": allowed_stats,
        "decisions": decisions,
        "n_held_candidates": clocks.N_TEST,
        "unavailable": clocks.N_TEST - len(held),
        "positive_issuers": len(lead),
        "most_positives_one_issuer": max(lead.values()),
        "checks": checks,
        "passed_forecast": all(checks.values()),
        "economic_checks": decisions["network"]["checks"],
        "passed_historical": all(checks.values()) and decisions["network"]["passed_historical"],
    }


def evaluate(spec, saved=None):
    observed = features.load(expected=FEATURES)
    table = clocks.load(expected=LABELS)
    buffer = io.StringIO(newline="")
    emit = csv.writer(buffer, lineterminator="\n").writerow
    emit(
        [
            "age",
            "key",
            "t0",
            "creator",
            "period",
            "cutoff",
            "latest",
            "blocked",
            "actual",
            "status",
            "low_nt",
            "high_nt",
            "stress_nt",
            *MODES,
            "signed",
            "network_choice",
            "linear_choice",
            "signed_choice",
            "rank_choice",
        ]
    )
    results, models = {}, {}
    for age in AGES:
        cohort = cases(table, observed, age)
        tag = str(age)
        scores, models[tag] = replay(cohort, age, spec["params"], saved[tag] if saved else None)
        results[tag] = evaluation(cohort, age, scores, models[tag], emit, spec)
    require(saved is None or saved.keys() == models.keys(), "Unexpected clock in fit archive")
    anchors = read(clocks.BASE / "report.json", read(clocks.BASE / "seal.json", LABELS)["report"])[
        "summary"
    ]["held"]["conditional"]
    for tag, group in results.items():
        stats = group["metrics"]["overall"]["network"]
        require(
            stats["n"] == anchors[tag]["n"]
            and stats["positive"] == anchors[tag]["positive"]
            and group["unavailable"] == anchors[tag]["unavailable"]
            and group["unblocked"]["overall"]["network"]["n"]
            == stats["n"] - anchors[tag]["blocked"],
            "Early predictor lost observations",
        )
    proof = {
        "plan": PLAN,
        "historical_only": True,
        "execution_allowed": False,
        "features": FEATURES,
        "labels": LABELS,
        "policy": POLICY,
        "arms": results,
        "passed_forecast": results["30"]["passed_forecast"],
        "passed_historical": results["30"]["passed_historical"],
    }
    return proof, models, buffer.getvalue().encode()


def deliver(*, build=False, retrain=False):
    spec = design()
    dest = BASE / "seal.json"
    if build:
        require(not dest.exists(), "Already sealed")
    if build or retrain:
        from threadpoolctl import threadpool_limits

        from . import trigger_net_fit

        require(trigger_net_fit.m is net, "Unrelated training code")
        with threadpool_limits(limits=1):
            report, models, tape = evaluate(spec)
    else:
        proof = read(dest)
        report, models, tape = evaluate(spec, read(BASE / "fits.json", proof["fits"]))
    doc = encode(report, pretty=True)
    fits = encode(models)
    payload = {
        "plan": PLAN,
        "code": digest(__file__),
        "execution_allowed": False,
        "fits": sha256(fits).hexdigest(),
        "report": sha256(doc).hexdigest(),
        "scores": sha256(tape).hexdigest(),
    }
    if build:
        from ton_ml_window import save

        save(BASE / "report.json", doc)
        save(BASE / "fits.json", fits)
        save(BASE / "scores.csv.gz", gzip.compress(tape, mtime=0))
        save(dest, encode(payload, pretty=True))
    require(
        read(dest) == payload
        and (BASE / "report.json").read_bytes() == doc
        and (BASE / "fits.json").read_bytes() == fits
        and unzip(BASE / "scores.csv.gz", 12_000_000) == tape,
        "Matched clock evidence changed",
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for action in ("build", "verify", "retrain"):
        mode.add_argument("--" + action, action="store_true")
    args = cli.parse_args()
    res = deliver(build=args.build, retrain=args.retrain)
    for tag, e in res["arms"].items():
        print(tag, e["metrics"]["overall"]["network"])
        print(e["checks"], e["economic_checks"])
    print("seal", digest(BASE / "seal.json"))
