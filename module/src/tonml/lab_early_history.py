"""Evaluate strictly early participant history on matched 30s and 60s TON launches."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from collections import Counter
from hashlib import sha256

from . import lab_early_fit as f
from . import lab_early_memory as mem
from .core import END, HOME, TON, digest, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_early_history"
PLAN = "226ff1410047b93a6b1e98926fbd5e0c9cb5465b648d0719d37126edcfdc57da"
PARENT = "7752180c925059c632615200ee4ff3b0351c5e6a48b8715122a39daa0c913b22"
PEOPLE = "4b2761d15a756bb40ff3c1a626cbce844cfa4f7b907fb4d8cc88409c63a2941e"
net = f.net
signed = f.signed
TAG = "network"
CONTROL = "without_history"


def design():
    spec = read(BASE / "plan.json", PLAN)
    old = f.design()
    require(
        spec["parent_code"] == digest(f.__file__)
        and spec["parent"] == digest(f.BASE / "seal.json") == PARENT
        and spec["memory_plan"] == mem.PLAN
        and spec["network"] == old["params"]
        and spec["early_features"] == f.FEATURES
        and spec["early_clock"] == f.LABELS
        and spec["r1"] == net.SEAL
        and spec["policy"] == f.POLICY
        and spec["clocks"] == old["schedule"]
        and spec["code"][signed.data.__name__] == digest(signed.data.__file__)
        and spec["historical_only"]
        and not spec["execution_allowed"],
        "Unexpected memory training design",
    )
    return spec


def context(r, age, memory):
    require(
        age in f.AGES
        and r.time == memory["t0"]
        and memory["history_until"] == net.pn.mem.midnight(r.time)
        and memory["history_until"] < memory["factory_utc"] <= r.time,
        "Future or incorrectly joined experience",
    )
    return net.row(r.obs, memory[str(age)])


def fit(history, inputs, age, cutoff, opts, saved):
    require(all(r.time + END <= cutoff for r in history), "Immature training labels")
    train = [
        {
            "t0": r.time,
            "available": r.time + END,
            "domain": "v31",
            "obs": r.obs,
            "target": r.responses,
            "key": r.key,
            "inputs": inputs[r.key],
        }
        for r in history
    ]
    meta, active = signed.data.prepare(train, cutoff)
    changes = [min(TON, signed.stress(r.outcome)) for r in history if not r.obs["blocked"]]
    hits = sum(net.v.MATRIX[r["target"][0]][2] for r in active)
    description = {
        k: meta[k] for k in ("inputs", "cutoff", "latest", "center", "scale", "n_active")
    }
    description.update(
        age=age,
        train_n=meta["n"],
        hits=hits,
        marginal=(hits + 0.5) / (len(active) + 1),
        execution_allowed=False,
        targets=sha256(encode(changes)).hexdigest(),
    )
    if age == 60:
        folder, seal = net.release()
        ref = next(
            v
            for v in read(folder / "training.json", seal["training"]).values()
            if v["cutoff"] == cutoff
        )
        require(
            ref["inputs"] == meta["inputs"]
            and ref["n"] == meta["n"]
            and ref["activation"] == len(active),
            "Minute model inputs disagree with R1",
        )
    if saved is not None:
        require(
            saved["meta"] == description and [w["seed"] for w in saved["nets"]] == list(net.SEEDS),
            "Training drift",
        )
        return saved
    import numpy as np

    from . import trigger_net_fit as learn

    x = np.array([signed.fitting.normalize(r, meta) for r in active])
    y = np.asarray([r["target"] for r in active], dtype=np.int64)
    require(x.shape == (len(active), net.D) and np.isfinite(x).all(), "Missing network inputs")
    direct = signed.fitting.optimize(
        x, [[(i, net.v.MATRIX[v["target"][0]][2]) for i, v in enumerate(active)]], 1.0
    )
    return {
        "meta": description,
        "nets": [learn.fit(x, y, "tree", seed, opts)[0] for seed in net.SEEDS],
        "linear": direct,
        "signed": signed.fit_head(x, changes),
    }


def forecast(obs, experience, model):
    values = net.row(obs, experience)
    if obs["blocked"]:
        return {"network": 0.0, "marginal": 0.0, "linear": 0.0, "signed": 0.0}
    meta = model["meta"]
    z = net.v.r.normalize(values, meta["center"], meta["scale"])
    members = [net.joint("tree", net.raw("tree", z, t)) for t in model["nets"]]
    require(len(members) == len(net.SEEDS), "Missing tree member")
    dist = net.v.valid([math.fsum(v) / len(members) for v in zip(*members, strict=True)])
    scores = {
        "marginal": meta["marginal"],
        "linear": signed.fitting.one_score(model["linear"], z, 0),
        "network": net.v.summarize(dist)["up20_low"],
        "signed": signed.fitting.one_score(model["signed"], z, 0),
    }
    require(all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values()), "Unbounded estimates")
    return scores


def replay(rows, age, memory, opts, saved):
    inputs = {r.key: context(r, age, memory[r.key]) for r in rows}
    fits, scores = {}, {}
    for period, cutoff in f.periods().items():
        history = [r for r in rows if r.time + END <= cutoff]
        test = [r for r in rows if r.period == period]
        require(
            (not test) == (period == "final") and all(r.time >= cutoff for r in test),
            "Bad fold start",
        )
        fitted = fit(
            history, inputs, age, cutoff, opts, saved[period] if saved is not None else None
        )
        fits[period] = fitted
        for r in test:
            require(r.key not in scores, "Repeated test launch")
            scores[r.key] = forecast(r.obs, memory[r.key][str(age)], fitted)
        if saved is None:
            import numpy as np

            from . import trigger_net_fit as learn

            sample = [r for r in (test if test else history) if not r.obs["blocked"]]
            sample = sample[:: max(1, len(sample) // 150)]
            batch = np.asarray(
                [
                    signed.fitting.normalize({"inputs": inputs[r.key]}, fitted["meta"])
                    for r in sample
                ]
            )
            dist = np.mean([learn.estimate("tree", w, batch) for w in fitted["nets"]], axis=0)
            derived = dist @ np.asarray([v[2] for v in net.v.MATRIX])
            check = np.asarray(
                [forecast(r.obs, memory[r.key][str(age)], fitted)[TAG] for r in sample]
            )
            require(np.max(np.abs(derived - check)) < 2e-12, "Batch and export differ")
            print("Fitted", age, period, len(history), len(test), flush=True)
    require(
        len(scores) == sum(r.period is not None for r in rows)
        and (saved is None or saved.keys() == fits.keys()),
        "Incomplete held records",
    )
    return scores, fits


def validate_r1(held, scores):
    ref = {r.key: r for r in signed.policy.benchmark.archive()}
    errors = []
    for r in held:
        anchor = ref.pop(r.key)
        require(
            anchor.time == r.time
            and anchor.issuer == r.issuer
            and anchor.period == r.period
            and r.responses[0] == anchor.outcome
            and (r.outcome.low, r.outcome.high) == (anchor.low, anchor.high),
            "Unmatched reference",
        )
        errors.append(abs(scores[r.key][TAG] - anchor.rates[2]))
    require(not ref and len(errors) == 9886 and max(errors) < 2e-12, "R1 scoring mismatch")
    return {"n": len(errors), "exact": errors.count(0.0), "max_error": max(errors)}


def compare(held, values, original, spec):
    pairs = {}
    for r in held:
        row = original[r.key]
        require(
            r.time == int(row["t0"])
            and r.issuer == row["creator"]
            and r.actual[2] == int(row["actual"])
            and values[r.key]["marginal"] == float(row["marginal"]),
            "Wrong matched activated cohort",
        )
        pairs[r.key] = {TAG: values[r.key][TAG], CONTROL: float(row[TAG])}
    stats, _ = f.metrics.statistics(held, pairs, (TAG, CONTROL), TAG, CONTROL, spec["bootstrap"])
    counts = Counter(r.issuer for r in held if r.actual[2])
    dominant = min(counts, key=lambda k: (-counts[k], k))
    missed = [r for r in held if r.issuer != dominant]
    stats["omit_top_creator"] = {
        tag: signed.ordinal.independent_metrics([(pairs[r.key][tag], r.actual[2]) for r in missed])
        for tag in (TAG, CONTROL)
    }
    new, base = stats["overall"][TAG], stats["overall"][CONTROL]
    checks = {
        "log_loss": new["log_loss"] < base["log_loss"],
        "brier": new["brier"] < base["brier"],
        "ap": new["ap"] >= base["ap"],
        "paired": all(x["ci95"][1] < 0 for x in stats["intervals"].values()),
        "december": stats["december"][TAG]["log_loss"] <= stats["december"][CONTROL]["log_loss"],
    }
    for name in ("other_than_jul25", "omit_top_creator"):
        a, b = stats[name][TAG], stats[name][CONTROL]
        checks[name] = a["log_loss"] <= b["log_loss"] and a["ap"] >= b["ap"]
    return {
        "metrics": stats,
        "checks": checks,
        "excluded": dominant,
        "excluded_positive": counts[dominant],
        "passed_forecast": all(checks.values()),
    }


def evaluate(spec, saved=None):
    observed = f.features.load(expected=f.FEATURES)
    table = f.clocks.load(expected=f.LABELS)
    memory = mem.load(expected=PEOPLE)
    previous = read(f.BASE / "seal.json", PARENT)
    old = read(f.BASE / "report.json", previous["report"])
    raw = unzip(f.BASE / "scores.csv.gz", 12_000_000)
    require(sha256(raw).hexdigest() == previous["scores"], "Changed matched controls")
    controls = {str(a): {} for a in f.AGES}
    for r in csv.DictReader(io.StringIO(raw.decode())):
        block = controls[r["age"]]
        require(r["key"] not in block, "Duplicate historical probability")
        block[r["key"]] = r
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
            *f.MODES,
            "signed",
            "network_choice",
            "linear_choice",
            "signed_choice",
            "rank_choice",
        ]
    )
    results, models = {}, {}
    for age in f.AGES:
        cohort = f.cases(table, observed, age)
        tag = str(age)
        scores, models[tag] = replay(
            cohort, age, memory, spec["network"], saved[tag] if saved else None
        )
        details = f.evaluation(cohort, age, scores, models[tag], emit, spec)
        held = [r for r in cohort if r.key in scores]
        matched = compare(held, scores, controls[tag], spec)
        require(
            matched["metrics"]["overall"][CONTROL] == old["arms"][tag]["metrics"]["overall"][TAG]
            and scores.keys() == controls[tag].keys(),
            "Compared different histories",
        )
        details["matched"] = matched
        details["passed_against_marginal"] = details.pop("passed_forecast")
        details["marginal_checks"] = details.pop("checks")
        details["passed_forecast"] = matched["passed_forecast"]
        details["passed_historical"] = (
            matched["passed_forecast"] and details["decisions"][TAG]["passed_historical"]
        )
        if age == 60:
            details["r1"] = validate_r1(held, scores)
        results[tag] = details
    require(saved is None or saved.keys() == models.keys(), "Unexpected clock in fit archive")
    proof = {
        "plan": PLAN,
        "historical_only": True,
        "execution_allowed": False,
        "features": f.FEATURES,
        "labels": f.LABELS,
        "policy": f.POLICY,
        "memory": PEOPLE,
        "baseline": PARENT,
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
        "Matched history evidence changed",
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
        print(e["matched"]["checks"], e["economic_checks"])
    print("seal", digest(BASE / "seal.json"))
