"""Calendar, numerical audit and repeatable evaluation of the ordinal study. No network."""

from __future__ import annotations

import csv
import gzip
import math
from collections import Counter
from hashlib import sha256

from . import ladder as m
from . import rolling, rolling_data, sizes
from .barriers import market_key
from .core import END, digest, encode, read, require
from .mark_runtime import TABLES
from .score import logistic
from .verify import table


def archive(spec):
    require(
        spec["inputs"]
        == {
            "calendar": rolling.PLAN,
            "labels.csv.gz": sizes.LABELS_SHA,
            "index.json": digest(TABLES / "index.json"),
            "scores.csv": digest(rolling.RELEASE / "scores.csv"),
        }
        and spec["final_cutoff"] == rolling.INITIAL,
        "Changed input archive",
    )
    raw = rolling_data.archive()
    labels = iter(sizes.load_rows())
    require(
        len(raw) == len({x["jetton"] for x in raw}) == spec["n_archive"],
        "Unexpected or repeated activation",
    )
    for x in raw:
        nets = []
        for size in m.SIZES:
            r = next(labels)
            require(
                x["jetton"] == r["jetton"]
                and x["t0"] == r["t0"]
                and x["eligible"] == r["eligible"]
                and x["period"] == r["split"]
                and size == r["size_nanoton"],
                "Unaligned amount or eligibility",
            )
            nets.append(r["net_main"])
        require(nets[0] == x["net"], "Baseline price differs from rolling")
        x["nets"] = tuple(nets)
    require(next(labels, None) is None, "Trailing amount records")
    return raw


def calendar(raw, spec):
    covered = []
    for (name, cutoff, block), rule in zip(rolling_data.folds(raw), spec["folds"], strict=True):
        check = [row for row in block if row["eligible"]]
        fit = rolling_data.before(raw, cutoff)
        require(
            rule == {"key": name, "cutoff": cutoff, "n_fit": len(fit), "n_score": len(check)}
            and all(row["t0"] >= cutoff for row in check),
            "Different walk-forward split",
        )
        covered.extend((r["jetton"], r["t0"]) for r in check)
        yield name, cutoff, fit, check
    rolling_ids = [
        (r["jetton"], int(r["activation_utc"]))
        for r in table(rolling.RELEASE / "scores.csv")
        if r["eligible"] == "1"
    ]
    require(
        covered == rolling_ids and len(covered) == len(set(covered)) == 9886,
        "Rolling and ladder differ in membership, order or identity",
    )
    cutoff = spec["final_cutoff"]
    fit = rolling_data.before(raw, cutoff)
    require(len(fit) == spec["final_n"], "Final training cohort changed")
    yield "final", cutoff, fit, []


def context(fit, cutoff):
    require(
        fit
        and len({x["jetton"] for x in fit}) == len(fit)
        and all(x["eligible"] and x["t0"] + END <= x["available"] <= cutoff for x in fit),
        "Incomplete, repeated or premature training observation",
    )
    hits = {str(size): [0] * len(m.LEVELS) for size in m.SIZES}
    h = sha256()
    for x in fit:
        h.update(encode([x["jetton"], x["t0"], x["available"], x["nets"]]))
        for size, net in zip(m.SIZES, x["nets"], strict=True):
            for j, y in enumerate(m.targets(net, size)):
                hits[str(size)][j] += y
    return {
        "factory": m.FACTORY,
        "plan": m.PLAN,
        "fit_n": len(fit),
        "cutoff": cutoff,
        "latest_available": max(x["available"] for x in fit),
        "training_sha256": h.hexdigest(),
        "curve_counts": dict(Counter(market_key(x) for x in fit)),
        "hits": hits,
    }


def standardize(fit):
    center = []
    scale = []
    for values in zip(*(m.inputs(x) for x in fit), strict=True):
        mean = math.fsum(values) / len(values)
        center.append(mean)
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))
        scale.append(sd if max(values) > min(values) else 1.0)
    return center, scale


def check_optimum(model, fit, cutoff, spec):
    """Independent gradient of the strictly convex objective, without the numerical optimizer."""
    m.validate(model, cutoff, len(fit))
    evidence = context(fit, cutoff)
    require(all(model[k] == v for k, v in evidence.items()), "Wrong fit metadata or prior")
    center, scale = standardize(fit)
    require(
        all(
            math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
            for a, b in zip(center + scale, model["center"] + model["scale"], strict=True)
        ),
        "Feature scaling includes a different cohort",
    )
    ridge = spec["ridge"]
    steps = model["steps"]
    weight = 1.0 / len(m.SIZES)
    common = [ridge["common"] * b for b in model["common"]]
    local = [[ridge["deviation"] * b for b in j["deviation"]] for j in steps]
    bias = [logistic(j["intercept"]) - 0.5 for j in steps]
    slopes = [ridge["barrier"] * (j["barrier"] - ridge["barrier_center"]) for j in steps]
    for x in fit:
        z = m.normalize(m.inputs(x), center, scale)
        shared = math.fsum(zj * w for zj, w in zip(z, model["common"], strict=True))
        err = [0.0] * len(steps)
        offsets = {}
        for net, size in zip(x["nets"], m.SIZES, strict=True):
            for j, (delta, y) in enumerate(
                zip(m.barriers(x, size), m.targets(net, size), strict=True)
            ):
                if j not in offsets:
                    offsets[j] = (
                        shared
                        + steps[j]["intercept"]
                        + math.fsum(a * b for a, b in zip(z, steps[j]["deviation"], strict=True))
                    )
                residual = weight * (logistic(offsets[j] + steps[j]["barrier"] * delta) - y)
                err[j] += residual
                slopes[j] += delta * residual
                if not y:
                    break
        for j in offsets:
            bias[j] += err[j]
            for i, value in enumerate(z):
                g = err[j] * value
                common[i] += g
                local[j][i] += g
    norm = max(abs(v) for row in (common, bias, slopes, *local) for v in row)
    require(norm <= 0.003, f"Ordinal weights fail independent gradient audit ({norm})")
    return norm


def predict(model, name, check):
    for x in check:
        for size, net in zip(m.SIZES, x["nets"], strict=True):
            p = m.probabilities(model, x, size)
            record = {
                "jetton": x["jetton"],
                "t0": x["t0"],
                "period": name,
                "size_nanoton": size,
                "net_main": net,
                "reserve_momentum": x["reserve_momentum"],
            }
            hits = model["hits"][str(size)]
            for k, y, h in zip(m.LEVELS, m.targets(net, size), hits, strict=True):
                record[f"p_{k}"] = p[k]
                record[f"y_{k}"] = y
                record[f"prior_{k}"] = (h + 0.5) / (model["fit_n"] + 1)
            yield record


def compare(actual, expected, tolerance=1e-12):
    """JSON replay can differ at the final bit across standard math libraries."""
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and actual.keys() == expected.keys(), "Changed JSON fields"
        )
        for key in expected:
            compare(actual[key], expected[key], tolerance)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), "Wrong list size")
        for a, b in zip(actual, expected, strict=True):
            compare(a, b, tolerance)
    elif isinstance(expected, float):
        require(
            type(actual) is float
            and math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance),
            "Numerical replay mismatch",
        )
    else:
        require(type(actual) is type(expected) and actual == expected, "Replay mismatch")


def checked_records(expected):
    """Match every saved row, including unavailable monetary values and all binary labels."""
    with gzip.open(m.BASE / "scores.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        saved = csv.DictReader(stream)
        for actual, ref in zip(saved, expected, strict=True):
            require(list(actual) == list(ref), "Ordinal table column mismatch")
            for key, value in ref.items():
                if type(value) is float:
                    compare(float(actual[key]), value)
                    # Preserve the exact published score for tie handling on other platforms.
                    ref[key] = float(actual[key])
                else:
                    require(actual[key] == ("" if value is None else str(value)), "Changed result")
            yield ref


def verify_release(*, refit=False):
    from .ladder_report import summary

    spec, lock = m.release()
    for name, pin in lock["files"].items():
        require(digest(m.BASE / name) == pin, "Modified ordinal evidence " + name)
    history = read(m.BASE / "history.json")
    require(set(history) == {s["key"] for s in spec["folds"]}, "Missing fold model")
    final, sha = m.load()
    models = {**history, "final": final}
    raw = archive(spec)
    gradients = []
    exact = 0

    def replay():
        nonlocal exact
        for key, cutoff, fit, check in calendar(raw, spec):
            model = models[key]
            gradients.append(check_optimum(model, fit, cutoff, spec))
            if refit:
                from .ladder_fit import train

                rerun = train(fit, cutoff)
                # Independent replay checks the original optimum too, so another CPU/BLAS
                # can recover the same solution to solver tolerance without identical bits.
                compare(rerun, model, 0.0005)
                exact += int(encode(rerun) == encode(model))
            yield from predict(model, key, check)

    records = list(checked_records(replay()))
    result = summary(records, spec)
    compare(result, read(m.BASE / "summary.json"))
    return {
        "check": "ok",
        "model_sha256": sha,
        "max_gradient": max(gradients),
        "audited_models": len(gradients),
        "refit_matches_byte_for_byte": exact if refit else None,
        "launches": result["primary"]["n"],
        "amount_rows": len(records),
        "primary": result["primary"],
        "execution_allowed": False,
    }
