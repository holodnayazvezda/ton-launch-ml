"""Isolate UTC-day and creator training weights in the same constrained model."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

from . import lab_issuer as parent
from . import lab_issuer_weight as weight
from . import trigger_net_data as source
from .core import END, encode, read, require, utc
from .price_assess import unzip

BASE = parent.BASE
PLAN = "79689ffc2068245d72855c5bd82b279b67f0d453e8d92f035e2e618f2bff8b31"
CAL = parent.calibration
ASSESS = parent.assessment
MODEL = CAL.base
ARMS = ("recency_ridge", "day_ridge", "creator_ridge")
TAGS = (CAL.REF, *ARMS)
HALF = 45 * CAL.DAY


def plan():
    spec = read(BASE / "trainweight_plan.json", PLAN)
    audit = read(BASE / "weight_seal.json", spec["parent_weight_audit"])
    require(
        audit["plan"] == weight.PLAN
        and spec["baseline_release"] == MODEL.SEAL
        and tuple(spec["arms"]) == ARMS
        and spec["execution_allowed"] is False,
        "Unexpected training-weight study",
    )
    return spec


def owner(x):
    return sha256(encode(x["owner"])).hexdigest()


def fit_weights(rows, cutoff):
    require(
        rows and all(x["t0"] + END <= cutoff and x["available"] <= cutoff for x in rows),
        "An outcome was not mature at the fit clock",
    )
    owners = Counter(owner(x) for x in rows)
    days = Counter(x["t0"] // CAL.DAY for x in rows)
    raw = [[], [], []]
    for row in rows:
        recency = math.exp2(-(cutoff - row["t0"]) / HALF)
        raw[0].append(recency)
        raw[1].append(recency / days[row["t0"] // CAL.DAY])
        raw[2].append(recency / owners[owner(row)])
    result = {}
    for key, w in zip(ARMS, raw, strict=True):
        norm = len(w) / math.fsum(w)
        result[key] = [v * norm for v in w]
        require(abs(math.fsum(result[key]) - len(w)) < 1e-10, "Training weights differ in total mass")
    return result


def group_concentration(rows, weights, group):
    total = {}
    for row, w in zip(rows, weights, strict=True):
        key = group(row)
        total[key] = total.get(key, 0.0) + w
    mass = math.fsum(total.values())
    return dict(
        count=len(total),
        max_share=max(total.values()) / mass,
        effective_groups=mass**2 / math.fsum(v * v for v in total.values()),
    )


def fit(train, cutoff):
    from sklearn.linear_model import LogisticRegression

    meta, active = source.prepare(train, cutoff)
    target = [x for x in active if x["target"][0] >= 2]
    xx = [MODEL.v.r.normalize(x["inputs"], meta["center"], meta["scale"]) for x in target]
    yy = [x["target"][0] == CAL.HIT_CLASS for x in target]
    weights = fit_weights(target, cutoff)
    fits = {}
    augmented_x = xx + [(0.0,) * MODEL.D] * 2
    augmented_y = yy + [False, True]
    for arm, w in weights.items():
        clf = LogisticRegression(C=0.1, max_iter=500, tol=1e-10)
        clf.fit(augmented_x, augmented_y, sample_weight=[*w, 0.5, 0.5])
        require(int(clf.n_iter_[0]) < 500, "Training-weight fit did not converge")
        beta = clf.coef_[0].tolist()
        intercept = float(clf.intercept_[0])
        for i, scored in zip(
            (0, len(xx) // 2, len(xx) - 1),
            clf.predict_proba([xx[0], xx[len(xx) // 2], xx[-1]])[:, 1],
            strict=True,
        ):
            require(
                abs(
                    MODEL.sigmoid(math.fsum(a * b for a, b in zip(xx[i], beta, strict=True)) + intercept)
                    - scored
                )
                < 1e-10,
                "Exported inference mismatch",
            )
        mass = math.fsum(w)
        fits[arm] = dict(
            beta=beta,
            intercept=intercept,
            mass=mass,
            weight_sha256=sha256(encode(w)).hexdigest(),
            effective_rows=mass**2 / math.fsum(v * v for v in w),
            pos_weight=math.fsum(v for v, y in zip(w, yy, strict=True) if y),
            max_row_share=max(w) / mass,
            days=group_concentration(target, w, lambda row: row["t0"] // CAL.DAY),
            creator=group_concentration(target, w, owner),
        )
    detail = {k: meta[k] for k in ("inputs", "n", "cutoff", "latest", "center", "scale")}
    return dict(detail, plan=PLAN, execution_allowed=False, fits=fits, finite=len(target), hits=sum(yy))


def projected(x, ref, model):
    if ref.blocked:
        return {name: ref.rates for name in TAGS}
    z = MODEL.v.r.normalize(x["inputs"], model["center"], model["scale"])
    p = ref.rates
    finite = 1 - p[6] - p[7]
    result = {CAL.REF: p}
    for arm, h in model["fits"].items():
        new = finite * MODEL.sigmoid(
            math.fsum(a * b for a, b in zip(z, h["beta"], strict=True)) + h["intercept"]
        )
        result[arm] = CAL.with_hit(p, new) if finite > 0 else p
    return result


def replay(fits=None):
    raw = source.archive()
    refs = {row.key: row for row in ASSESS.archive()}
    learned = {}
    predictions = []
    for name, cutoff, train, test in source.rd.folds(raw):
        model = fit(train, cutoff) if fits is None else fits[name]
        owners = {owner(r) for r in train}
        ref, _ = source.prepare(train, cutoff)
        require(
            all(model[k] == ref[k] for k in ("inputs", "n", "cutoff", "latest", "center", "scale"))
            and model["plan"] == PLAN
            and set(model["fits"]) == set(ARMS),
            "Fit changed or time leakage",
        )
        learned[name] = model
        for row in test:
            old = refs.pop(row["key"])
            owner_key = owner(row)
            require(
                old.period == name
                and old.time == row["t0"]
                and old.issuer == owner_key
                and old.blocked == row["obs"]["blocked"]
                and old.outcome == row["target"][0],
                "Creator scoring rows differ from R1",
            )
            predictions.append(
                (
                    old,
                    projected(row, old, model),
                    dict(cutoff=cutoff, latest_available=model["latest"], seen=owner_key in owners),
                )
            )
    require(not refs, "Held cohort changed")
    return learned, predictions


def weighted_scores(rows, estimand, tag):
    w = weight.weights_for(rows, estimand)
    paired = [(x, {weight.TAGS[0]: p[CAL.REF], weight.TAGS[1]: p[tag]}, meta) for x, p, meta in rows]
    return weight.rates_for(paired, w)[weight.TAGS[1]]


def deltas(rows, estimand, tag, use):
    seg = [(utc(a) // CAL.DAY, utc(b) // CAL.DAY) for a, b in weight.plan()[0]["calendar"]["periods"]]
    w = weight.weights_for(rows, estimand)
    aligned = [(x, {weight.TAGS[0]: p[use], weight.TAGS[1]: p[tag]}, meta) for x, p, meta in rows]
    return weight.paired(aligned, w, seg)


def summarized(rows):
    result = ASSESS.evaluate(rows, tags=TAGS, plan=PLAN)
    unseen = [a for a in rows if not a[2]["seen"]]
    seen = [a for a in rows if a[2]["seen"]]
    result["owner_transfer"] = dict(
        seen=ASSESS.scores(seen, tags=TAGS), unseen=ASSESS.scores(unseen, tags=TAGS)
    )
    result["weighted_scores"] = {
        k: {tag: weighted_scores(rows, k, tag) for tag in TAGS} for k in weight.ESTIMANDS
    }
    scores = result["weighted_scores"]
    overall = result["overall"]
    dec = result["december"]
    verdicts = {}
    for candidate, target in (("day_ridge", "utc_day"), ("creator_ridge", "creator")):
        diagnostics = deltas(rows, target, candidate, "recency_ridge")
        cc = scores[target][candidate]["log_loss"]
        tests = dict(
            beats_r1_macro=cc < scores[target][CAL.REF]["log_loss"],
            beats_recency_macro=cc < scores[target]["recency_ridge"]["log_loss"],
            time_interval=diagnostics["calendar_bootstrap"]["intervals"]["log_loss"]["q975"] < 0,
            creator_interval=diagnostics["creator_bootstrap"]["intervals"]["log_loss"]["q975"] < 0,
            not_worse_ll=overall[candidate]["log_loss"] <= overall[CAL.REF]["log_loss"],
            not_worse_ap=overall[candidate]["ap"] >= overall[CAL.REF]["ap"],
            not_worse_december_ll=dec[candidate]["log_loss"] <= dec[CAL.REF]["log_loss"],
        )
        verdicts[candidate] = dict(
            estimand=target, against_age_only=diagnostics, checks=tests, passed=all(tests.values())
        )
    result["weight_checks"] = verdicts
    return result


def deliver(root, *, build=False):
    plan()
    if build:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            fits, rows = replay()
    else:
        card = read(root / "trainweight_seal.json")
        fits, rows = replay(read(root / "trainweight_models.json", card["models"]))
    report = summarized(rows)
    raw = ASSESS.log_bytes(rows, tags=TAGS)
    objects = dict(models=fits, report=report)
    seal = dict(
        plan=PLAN,
        execution_allowed=False,
        baseline=MODEL.SEAL,
        scores=sha256(raw).hexdigest(),
        **{name: sha256(encode(item, pretty=True)).hexdigest() for name, item in objects.items()},
    )
    if build:
        root.mkdir(parents=True, exist_ok=True)
        for name, value in dict(**objects, seal=seal).items():
            with (root / ("trainweight_" + name + ".json")).open("xb") as file:
                file.write(encode(value, pretty=True))
        with (root / "trainweight_scores.csv.gz").open("xb") as file:
            file.write(gzip.compress(raw, compresslevel=5, mtime=0))
    require(
        read(root / "trainweight_seal.json") == seal
        and all(
            read(root / ("trainweight_" + key + ".json"), seal[key]) == value
            for key, value in objects.items()
        )
        and unzip(root / "trainweight_scores.csv.gz", 15_000_000) == raw,
        "Training-weight comparison changed",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    if args.build or args.verify:
        report = deliver(args.out, build=args.build)
    else:
        card = read(args.out / "trainweight_seal.json")
        require(card["plan"] == PLAN and card["baseline"] == MODEL.SEAL, "Wrong training-weight report")
        report = read(args.out / "trainweight_report.json", card["report"])
    if args.json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    else:
        ASSESS.show(report)
        for arm, record in report["weight_checks"].items():
            print(
                arm,
                record["estimand"],
                record["against_age_only"]["calendar_bootstrap"]["intervals"]["log_loss"],
                record["checks"],
            )
        unseen = report["owner_transfer"]["unseen"]
        print("Unseen in training", unseen[CAL.REF]["n"], "events", unseen[CAL.REF]["positive"])
        print("LL", {t: unseen[t]["log_loss"] for t in TAGS})


if __name__ == "__main__":
    main()
