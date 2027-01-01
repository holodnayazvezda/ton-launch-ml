"""Evaluate the transfer of adaptive exit labels across contract generations."""

from __future__ import annotations

import argparse
import gzip
import math
from hashlib import sha256
from pathlib import Path

from . import lab_legacy_clock as clock
from . import trigger_calibration as c
from . import trigger_calibration_assess as qa
from . import trigger_net_data as source
from .core import END, HOME, digest, encode, read, require
from .price_assess import unzip

BASE = HOME / "lab_legacy_transfer"
PLAN = "5a2f5f4f35abe3b251f8778a5316f39f3c507f7a1b26b76ca327403c087c4a59"
LEGACY = "07a830eb971963b2bdc16e5a001cd92f776e7b917c3baa14f2d5fb911b7ed7e9"
VERSIONS = clock.old.VERSIONS
CANDIDATES = ("ridge_modern40", "transfer_index", "transfer_storage")
TAGS = (c.REF, *CANDIDATES)


def design():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["baseline"] == c.base.SEAL
        and doc["legacy"] == LEGACY
        and doc["c"] == 0.1
        and doc["legacy_weight"] == 0.25
        and tuple(doc["candidates"]) == CANDIDATES
        and doc["execution_allowed"] is False,
        "Unexpected transfer study",
    )
    return doc


def legacy():
    require(digest(clock.BASE / "seal.json") == LEGACY, "Wrong archived label release")
    labels, _ = clock.load()
    features = {x["jetton"]: x for x in clock.prior.features()}
    result = []
    for row in labels:
        modern = features.pop(row["jetton"])
        require(all(modern[k] == row[k] for k in ("t0", "available", "domain")), "Bad feature alignment")
        result.append(dict(**row, raw=tuple(modern["obs"]["raw"]), blocked=modern["obs"]["blocked"]))
    require(not features and len(result) == 8608, "Bad legacy coverage")
    return result


def vector(raw, domain, meta):
    require(domain == "v31" or domain in VERSIONS, "Invalid curve generation")
    base = c.base.v.r.normalize(raw, meta["center"], meta["scale"])
    return (*base, *(float(domain == v) for v in VERSIONS))


def fit(train, legacy_data, cutoff):
    from sklearn.linear_model import LogisticRegression

    spec = design()
    active = [r for r in train if not r["obs"]["blocked"]]
    require(
        active
        and all(r["available"] == r["t0"] + END <= cutoff and r["domain"] == "v31" for r in train),
        "Wrong historical cutoff",
    )
    center, scale = c.base.pn.domain.normalize([tuple(x["obs"]["raw"]) for x in active])
    fitmeta = dict(
        center=center,
        scale=scale,
        cutoff=cutoff,
        latest=max(r["available"] for r in train),
        n=len(train),
        tree=c.base.SEAL,
        plan=PLAN,
        inputs=source.signature(train),
        execution_allowed=False,
    )
    finite = [r for r in active if r["target"][0] >= 2]
    base = [
        (vector(r["obs"]["raw"], "v31", fitmeta), r["target"][0] == c.HIT_CLASS, 1.0) for r in finite
    ]
    past = [x for x in legacy_data if not x["blocked"] and x["available"] <= cutoff]
    require(
        all(x["available"] == x["t0"] + clock.prior.MATURITY and x["training_only"] for x in past),
        "Legacy sample crossed cutoff",
    )
    heads = {}
    for tag in CANDIDATES:
        added = []
        if tag.startswith("transfer_"):
            law = tag.removeprefix("transfer_")
            for r in past:
                target = r[law]["outcome"]
                if target["status"] in ("bounded", "strict"):
                    added.append(
                        (
                            vector(r["raw"], r["domain"], fitmeta),
                            bool(target["y"]["20"][0]),
                            spec["legacy_weight"],
                        )
                    )
        obs = base + added + [((0.0,) * 43, False, 0.5), ((0.0,) * 43, True, 0.5)]
        x, y, w = zip(*obs, strict=True)
        clf = LogisticRegression(C=spec["c"], max_iter=500, tol=1e-10)
        clf.fit(x, y, sample_weight=w)
        require(int(clf.n_iter_[0]) < 500, "Nonconverging ridge")
        coefficients = clf.coef_[0].tolist()
        intercept = float(clf.intercept_[0])
        for z, q in zip((x[0], x[-1]), clf.predict_proba([x[0], x[-1]])[:, 1], strict=True):
            require(
                abs(
                    c.base.sigmoid(
                        math.fsum(a * b for a, b in zip(z, coefficients, strict=True)) + intercept
                    )
                    - q
                )
                < 1e-10,
                "Portable inference differs",
            )
        heads[tag] = dict(
            beta=coefficients,
            intercept=intercept,
            legacy=len(added),
            legacy_hits=sum(y for _, y, _ in added),
            modern=len(base),
            modern_hits=sum(y for _, y, _ in base),
        )
    return dict(**fitmeta, heads=heads)


def predict(raw, p, blocked, model):
    if blocked:
        return {k: p for k in CANDIDATES}
    x = vector(raw, "v31", model)
    finite = 1 - p[6] - p[7]
    results = {}
    for k, item in model["heads"].items():
        z = math.fsum(a * b for a, b in zip(x, item["beta"], strict=True)) + item["intercept"]
        results[k] = c.with_hit(p, finite * c.base.sigmoid(z))
    return results


def replay(build, root):
    known = source.archive()
    registered = {x.key: x for x in qa.archive()}
    estimates = []
    fits = {}
    if build:
        from threadpoolctl import threadpool_limits

        past = legacy()
        with threadpool_limits(limits=1):
            fits = {name: fit(train, past, cutoff) for name, cutoff, train, _ in source.rd.folds(known)}
    else:
        fits = read(root / "fits.json", read(root / "seal.json")["fits"])
    for name, cutoff, train, test in source.rd.folds(known):
        weights = fits[name]
        require(
            weights["cutoff"] == cutoff
            and weights["n"] == len(train)
            and weights["latest"] == max(x["available"] for x in train) <= cutoff
            and weights["inputs"] == source.signature(train),
            "Fit population differs",
        )
        for r in test:
            correct = registered.pop(r["key"])
            require(
                correct.period == name
                and correct.time == r["t0"]
                and correct.outcome == r["target"][0]
                and correct.blocked == r["obs"]["blocked"],
                "Different held outcomes",
            )
            scores = predict(r["obs"]["raw"], correct.rates, correct.blocked, weights)
            estimates.append(
                (
                    correct,
                    {c.REF: correct.rates, **scores},
                    dict(cutoff=cutoff, latest_available=weights["latest"]),
                )
            )
        print(
            name,
            len(train),
            len(test),
            [weights["heads"][k]["legacy_hits"] for k in CANDIDATES],
            flush=True,
        )
    require(not registered, "Unmatched evaluation")
    return estimates, fits


def deliver(root=BASE, *, build=False):
    design()
    rows, fits = replay(build, root)
    report = qa.evaluate(rows, tags=TAGS, plan=PLAN)
    plain = "ridge_modern40"
    scored = report["overall"]
    report["transfer_vs_modern_only"] = {
        t: scored[t]["log_loss"] - scored[plain]["log_loss"] for t in TAGS[2:]
    }
    report["support_by_fold"] = {
        fold: {
            tag: {k: v for k, v in head.items() if k not in ("beta", "intercept")}
            for tag, head in card["heads"].items()
        }
        for fold, card in fits.items()
    }
    content = {"fits": fits, "report": report, "model": fits["final"]}
    raw = qa.log_bytes(rows, tags=TAGS)
    seal = dict(
        plan=PLAN,
        baseline=c.base.SEAL,
        legacy=LEGACY,
        execution_allowed=False,
        scores=sha256(raw).hexdigest(),
        **{name: sha256(encode(val, pretty=True)).hexdigest() for name, val in content.items()},
    )
    if build:
        root.mkdir(parents=True, exist_ok=True)
        for k, item in dict(**content, seal=seal).items():
            with (root / (k + ".json")).open("xb") as out:
                out.write(encode(item, pretty=True))
        with (root / "scores.csv.gz").open("xb") as out:
            out.write(gzip.compress(raw, compresslevel=5, mtime=0))
    require(
        read(root / "seal.json") == seal
        and unzip(root / "scores.csv.gz", 15_000_000) == raw
        and all(read(root / (k + ".json"), seal[k]) == item for k, item in content.items()),
        "Different evaluation",
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    cli.add_argument("--out", type=Path, default=BASE)
    args = cli.parse_args()
    if args.build or args.verify:
        doc = deliver(args.out, build=args.build)
    else:
        seal = read(args.out / "seal.json")
        require(seal["plan"] == PLAN, "Unknown release")
        doc = read(args.out / "report.json", seal["report"])
    qa.show(doc)
    print("Разница с линейной моделью на v3.1", doc["transfer_vs_modern_only"])
