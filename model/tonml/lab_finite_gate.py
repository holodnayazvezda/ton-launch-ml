"""Fit one cumulative logistic score on finite TON payout intervals."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from hashlib import sha256
from pathlib import Path

from . import trigger_calibration_assess as assess
from . import trigger_hurdle as ridge
from . import trigger_net_data as data
from .core import END, HOME, TON, digest, encode, read, require
from .price_assess import unzip
from .window_report import metrics

BASE = HOME / "lab_finite_gate"
PLAN = "7fd0222684f523183eae5699a44995afa8adb2e8d508039eb28c5bf3a869713f"
REF, DIRECT, ORDINAL, MIX = TAGS = (ridge.c.REF, "ridge_direct", "finite_ordinal", "ordinal_mix_25")
GOAL = assess.GOAL
PENALTY = 0.1
HIT = TON // 5
MODEL = ridge.MODEL
META = ("inputs", "n", "cutoff", "latest", "center", "scale")


def plan():
    spec = read(BASE / "plan.json", PLAN)
    control = read(ridge.BASE / "seal.json", spec["direct_control_seal"])
    require(
        spec["baseline"] == MODEL.SEAL == control["baseline"]
        and control["plan"] == ridge.PLAN
        and spec["maturity_seconds"] == END == 1025
        and spec["execution_allowed"] is control["execution_allowed"] is False,
        "Changed ordinal plan or locked binary control",
    )
    return control


def load(*, expected=None):
    """Load the archived final fit and optionally pin its publication hash."""
    plan()
    seal = read(BASE / "seal.json", expected)
    m = read(BASE / "fits.json", seal["fits"])["final"]
    require(
        seal["baseline"] == MODEL.SEAL
        and m["plan"] == seal["plan"] == PLAN
        and m["execution_allowed"] is seal["execution_allowed"] is False
        and m["latest"] <= m["cutoff"] == MODEL.pn.domain.FINAL
        and m["n"] == 14315
        and len(m["center"]) == len(m["scale"]) == len(m["beta"]) == MODEL.D
        and all(math.isfinite(x) for k in ("center", "scale", "beta") for x in m[k])
        and math.isfinite(m["intercept"])
        and 0.001 < m["gap"] < 20
        and min(m["scale"]) > 0,
        "Changed final ordinal fit",
    )
    return m, digest(BASE / "seal.json")


def ordinal_class(label, low, high):
    if label == 0:
        require(low == high == 0, "Invalid miss row")
        return None
    if label == 1:
        require(low is high is None, "Unknown outcome has a monetary endpoint")
        return None
    require(low is not None and high is not None and low <= high, "Invalid finite interval")
    y = MODEL.v.MATRIX[label]
    require(y[2:4] == (int(low >= HIT), int(high >= HIT)), "Wrong inclusive threshold")
    return y[2] + y[3]


def objective(theta, xs, labels, weight):
    import numpy as np
    from scipy.special import expit

    beta, intercept, log_gap = theta[:-2], theta[-2], theta[-1]
    gap = math.exp(log_gap)
    upper_logit = xs @ beta + intercept
    lower_logit = upper_logit - gap
    no, mid, yes = (labels == k for k in range(3))

    middle_scale = -math.expm1(-gap)
    lp = np.empty_like(upper_logit)
    lp[no] = -np.logaddexp(0.0, upper_logit[no])
    lp[mid] = (
        -np.logaddexp(0.0, -upper_logit[mid])
        - np.logaddexp(0.0, lower_logit[mid])
        + math.log(middle_scale)
    )
    lp[yes] = -np.logaddexp(0.0, -lower_logit[yes])

    d_score = np.empty_like(lp)
    d_score[no] = -expit(upper_logit[no])
    d_score[mid] = expit(-upper_logit[mid]) - expit(lower_logit[mid])
    d_score[yes] = expit(-lower_logit[yes])
    d_gap = np.zeros_like(lp)
    d_gap[mid] = expit(lower_logit[mid]) + math.exp(-gap) / middle_scale
    d_gap[yes] = -d_score[yes]

    d_score *= weight
    value = -float(weight @ lp) + float(beta @ beta) / (2 * PENALTY)
    derivative = np.r_[beta / PENALTY - xs.T @ d_score, -d_score.sum(), -gap * (weight @ d_gap)]
    return value, derivative


def check_gradient():
    import numpy as np

    xs = np.asarray([[0.5, 0.1], [-1.0, 0.7], [0.0, -0.5], [2.4, -2.0], [0.0, 0.0]])
    labels = np.asarray([0, 2, 1, 0, 2])
    weight = np.asarray([1.0, 1.0, 2.0, 1.0, 0.5])
    at = np.asarray([0.3, -0.15, -1.7, math.log(2.5)])
    _, estimate = objective(at, xs, labels, weight)
    step = 1e-5
    for j in range(len(at)):
        delta = np.zeros_like(at)
        delta[j] = step
        a = objective(at + delta, xs, labels, weight)[0]
        b = objective(at - delta, xs, labels, weight)[0]
        require(abs((a - b) / (2 * step) - estimate[j]) < 1e-7, "Wrong ordinal likelihood gradient")


def fit(train, meta):
    import numpy as np
    from scipy.optimize import minimize

    xx, yy = [], []
    for r in train:
        y = ordinal_class(r["target"][0], *r["bounds"])
        if y is not None:
            xx.append(normalize(r, meta))
            yy.append(y)
    counts = [yy.count(k) for k in range(3)]
    pseudo = [0.25, 0.25, 0.5]
    xs = np.asarray(xx + [(0.0,) * MODEL.D] * 3)
    labels = np.asarray(yy + [0, 1, 2])
    weight = np.asarray([1.0] * len(yy) + pseudo)
    none, straddle, hit = (n + p for n, p in zip(counts, pseudo, strict=True))
    upper = math.log((straddle + hit) / none)
    lower = math.log(hit / (none + straddle))
    initial = np.asarray([0.0] * MODEL.D + [upper, math.log(upper - lower)])
    bounds = (math.log(0.001), math.log(20))
    result = minimize(
        objective,
        initial,
        (xs, labels, weight),
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * (MODEL.D + 1) + [bounds],
        options=dict(maxiter=1000, ftol=1e-14, gtol=1e-7),
    )
    theta = result.x
    grad_max = float(np.abs(result.jac).max())
    require(
        result.success
        and np.isfinite(theta).all()
        and bounds[0] < theta[-1] < bounds[1]
        and grad_max < 0.01,
        f"Ordinal optimization failed ({result.message}, |gradient|={grad_max:.4g})",
    )
    return dict(
        **{k: meta[k] for k in META},
        grouped_finite=counts,
        beta=theta[:-2].tolist(),
        intercept=float(theta[-2]),
        gap=math.exp(theta[-1]),
        iterations=int(result.nit),
        max_abs_gradient=grad_max,
        objective=float(result.fun),
        plan=PLAN,
        execution_allowed=False,
    )


def normalize(row, meta):
    return MODEL.v.r.normalize(row["inputs"], meta["center"], meta["scale"])


def logit(head, x):
    return math.fsum(a * b for a, b in zip(head["beta"], x, strict=True)) + head["intercept"]


def modeled(x, original, blocked, model):
    score = logit(model, x)
    upper = MODEL.sigmoid(score)
    lower = MODEL.sigmoid(score - model["gap"])
    require(0 <= lower <= upper <= 1, "Unordered cumulative probabilities")
    finite = 1 - original[6] - original[7]
    if blocked or finite <= 0:
        variants = {ORDINAL: original, MIX: original}
    else:
        hit = finite * lower
        variants = {
            ORDINAL: ridge.c.with_hit(original, hit),
            MIX: ridge.c.with_hit(original, 0.25 * hit + 0.75 * original[GOAL]),
        }
    return variants, (lower, upper)


def forecast(prefix, fit, bundle, *, anchor=None):
    """Score only the first-minute snapshot for a prospective comparison."""
    m, version = fit
    anchor = MODEL.forecast(prefix, bundle) if anchor is None else anchor
    require(
        anchor["version"] == bundle["version"] == MODEL.SEAL
        and anchor["execution_allowed"] is False
        and anchor["prefix_sha256"] == sha256(encode(prefix)).hexdigest()
        and anchor["history_sha256"] == bundle["reference"].references.get("history")
        and anchor["t0"] >= m["cutoff"]
        and m["plan"] == PLAN,
        "Wrong input clock or R1 anchor",
    )
    result = {k: anchor[k] for k in ("jetton", "t0", "prefix_sha256", "history_sha256", "status")}
    result.update(
        version=version, anchor_version=MODEL.SEAL, conditional_only=True, execution_allowed=False
    )
    if anchor["status"] != "ok":
        return dict(result, estimates=None, reason=anchor["reason"])
    identity = MODEL.pn.people.interaction(
        dict(prefix["launch"], account=anchor["jetton"]),
        [dict(e, account=e["account"].upper()) for e in prefix["events"]],
    )
    experience, _ = bundle["reference"].history.describe(identity)
    state = MODEL.v.r.entry_model.state(prefix)
    observation = MODEL.v.r.before(MODEL.v.market_inputs(prefix), state)
    require(observation["blocked"] == anchor["blocked"], "Tradeability differs")
    raw = MODEL.row(observation, experience["experience"])
    x = normalize({"inputs": raw}, m)
    original = tuple(anchor["probabilities"][REF][k] for k in ridge.c.ENDPOINTS)
    variants, _ = modeled(x, original, observation["blocked"], m)
    return dict(
        result, estimates={k: dict(zip(ridge.c.ENDPOINTS, p, strict=True)) for k, p in variants.items()}
    )


def estimates(row, old, model, control):
    x = normalize(row, model)
    variants, ordinal = modeled(x, old.rates, old.blocked, model)
    direct = ridge.estimates(row["inputs"], old.rates, old.blocked, control)[DIRECT]
    diagnostic = dict(
        ordinal=ordinal,
        separate=tuple(MODEL.sigmoid(logit(control["heads"][name], x)) for name in ("direct", "upper")),
    )
    return {REF: old.rates, DIRECT: direct, **variants}, diagnostic


def separate_slopes(control):
    a = control["heads"]["direct"]["beta"]
    b = control["heads"]["upper"]["beta"]
    scale = math.hypot(*a) * math.hypot(*b)
    return math.fsum(x * y for x, y in zip(a, b, strict=True)) / scale if scale else None


def old_scores(seal):
    raw = unzip(ridge.BASE / "scores.csv.gz", 15_000_000)
    require(sha256(raw).hexdigest() == seal["scores"], "Published direct scores changed")
    rows = {r["key"]: r for r in csv.DictReader(io.StringIO(raw.decode()))}
    require(len(rows) == 9886, "Wrong direct comparator membership")
    return rows


def replay(seal, stored=None):
    control = read(ridge.BASE / "fits.json", seal["fits"])
    original = {r.key: r for r in assess.archive()}
    locked = old_scores(seal)
    fits, predictions, diagnostics = {}, [], []
    if stored is None:
        check_gradient()
    for name, cutoff, train, test in data.rd.folds(data.archive()):
        meta, active = data.prepare(train, cutoff)
        compare = control[name]
        model = fit(active, meta) if stored is None else stored[name]
        counts = model["grouped_finite"]
        heads = compare["heads"]
        require(
            all(compare[k] == model[k] == meta[k] for k in META)
            and model["plan"] == PLAN
            and model["execution_allowed"] is False
            and model["latest"] <= cutoff
            and model["gap"] > 0
            and len(model["beta"]) == MODEL.D
            and counts[2] == heads["direct"]["hit"]
            and sum(counts[1:]) == heads["upper"]["hit"]
            and sum(counts) == heads["direct"]["records"]
            and counts
            == [sum(ordinal_class(r["target"][0], *r["bounds"]) == k for r in active) for k in range(3)],
            "Changed finite risk set or fitted clock",
        )
        fits[name] = model
        for r in test:
            old = original.pop(r["key"])
            ref = locked.pop(old.key)
            require(
                old.period == name == ref["period"]
                and cutoff == int(ref["cutoff"]) <= old.time == r["t0"] == int(ref["t0"])
                and old.blocked == r["obs"]["blocked"]
                and old.outcome == r["target"][0]
                and (old.low, old.high) == r["bounds"]
                and old.actual[GOAL] == int(ref["observed"]),
                "Changed score row or cash endpoint",
            )
            estimates_by_tag, diagnostic = estimates(r, old, model, compare)
            require(
                estimates_by_tag[DIRECT][GOAL] == float(ref["ridge_direct_up20_low"])
                and estimates_by_tag[REF][GOAL] == float(ref["tree_up20_low"]),
                "Locked binary control forecast did not reproduce",
            )
            stamp = dict(cutoff=cutoff, latest_available=model["latest"])
            predictions.append((old, estimates_by_tag, stamp))
            y = ordinal_class(old.outcome, old.low, old.high)
            if y is not None:
                diagnostics.append((name, y, diagnostic))
        print(name, "training labels", counts, "held", len(test), flush=True)
    require(not original and not locked, "Missing historical score rows")
    return fits, predictions, diagnostics, {name: separate_slopes(v) for name, v in control.items()}


def proportional_odds(rows):
    def report(group):
        counts = [sum(y == k for _, y, _ in group) for k in range(3)]
        quality = {}
        for tag in ("ordinal", "separate"):
            quality[tag] = {
                endpoint: metrics([(p[tag][i], int(y >= (2 - i))) for _, y, p in group])
                for i, endpoint in enumerate(("lower", "upper"))
            }
        return dict(classes=counts, quality=quality)

    return dict(
        pooled=report(rows),
        december=report([r for r in rows if r[0].startswith("dec")]),
        periods={tag: report([r for r in rows if r[0] == tag]) for tag in sorted({r[0] for r in rows})},
    )


def deliver(root, *, build=False, retrain=False):
    from contextlib import nullcontext

    source = plan()
    existing = None if build else read(root / "seal.json")
    if build:
        require(not (root / "seal.json").exists(), "Already sealed")
    if build or retrain:
        from threadpoolctl import threadpool_limits

        context = threadpool_limits(limits=1)
    else:
        context = nullcontext()
    with context:
        fitted, rows, diagnostic, slope_cosines = replay(
            source, None if build or retrain else read(root / "fits.json", existing["fits"])
        )
    report = assess.evaluate(rows, tags=TAGS, plan=PLAN)
    ordinal = proportional_odds(diagnostic)
    require(ordinal["pooled"]["classes"][1:] == [345, 89], "Different straddler or hit coverage")
    report["ordinal_diagnostic"] = ordinal
    report["separate_slope_cosines"] = slope_cosines
    deltas = {
        tag: {k: report["overall"][tag][k] - report["overall"][DIRECT][k] for k in ("log_loss", "ap")}
        for tag in (ORDINAL, MIX)
    }
    report["vs_binary_direct"] = deltas
    report["eligible_for_prospective"] = [
        tag
        for tag, delta in deltas.items()
        if report["comparison"][tag]["passed"] and delta["log_loss"] < 0 and delta["ap"] >= 0
    ]
    raw = assess.log_bytes(rows, tags=TAGS)
    artifacts = dict(fits=fitted, report=report)
    seal = dict(
        plan=PLAN,
        baseline=MODEL.SEAL,
        scores=sha256(raw).hexdigest(),
        execution_allowed=False,
        **{k: sha256(encode(v, pretty=True)).hexdigest() for k, v in artifacts.items()},
    )
    if build:
        root.mkdir(parents=True, exist_ok=True)
        for key, content in dict(**artifacts, seal=seal).items():
            with (root / (key + ".json")).open("xb") as file:
                file.write(encode(content, pretty=True))
        with (root / "scores.csv.gz").open("xb") as file:
            file.write(gzip.compress(raw, 5, mtime=0))
    require(
        read(root / "seal.json") == seal
        and unzip(root / "scores.csv.gz", 15_000_000) == raw
        and all(read(root / (key + ".json"), seal[key]) == item for key, item in artifacts.items()),
        "Ordinal experiment differs from the sealed artifact",
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--retrain", action="store_true")
    cli.add_argument("--out", type=Path, default=BASE)
    args = cli.parse_args()
    assess.show(deliver(args.out, build=args.build, retrain=args.retrain))
