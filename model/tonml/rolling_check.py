"""Audit withheld predictions, calibration chronology and source provenance without ML dependencies."""

from __future__ import annotations

import math
from pathlib import Path

from . import rolling as model
from . import rolling_data as data
from .core import HOME, digest, iso, put, read, require, save
from .dist_assess import group
from .mark_plan import STAKE
from .mark_runtime import CURRENT, SPLITS
from .market import market_scores
from .rolling import ASSETS, HEADS, INITIAL, PARTS, PLAN, RELEASE
from .rolling_metrics import assess, scored, show
from .score import apply_calibration
from .verify import check_fields, lines, table
from .window_report import csv_bytes, metrics

LOCK = "e4559502a3e0b499a5f5a1b2e4b0ca10aea7097d78125739c9767ae2206d4461"
WEIGHTS = "8dfc174cfc0abe3460c83da6e855daa91c879238b1123727a28ab466fcd48a73"
QUOTE = {
    "development": "61abc2526dfa99efac41b1d0bddb4844f5fe4b7a2d48a6b7c4236780afbdd55b",
    "later": "5fc3f9b65171da58438d5d87ff6bb05f04999c3dee9c37ad1e986fe5cd0686a0",
    "dec13": "a602474fc9e5e74948b8683944973ad3c75c20c40436fdd7103e6ebe573e6dcd",
    "dec24": "91c1e10bfaefad83bb4f60c6a6de2489be14e2c841eb7baf05b781db11dfcd2e",
}


def frozen(folder=RELEASE):
    root = Path(folder)
    lock = read(root / "seal.json", LOCK)
    check_fields(lock, plan=PLAN)
    for k, sha in lock["files"].items():
        require(digest(root / k) == sha, "Modified temporal forecast evidence")
    m, sha = model.load(root)
    require(
        sha == WEIGHTS and m["cutoff"] == INITIAL and not read(root / "sources.json"),
        "Invalid rolling release",
    )
    return m, sha


def inspect(root, rows, cutoff, *, pin=None, verify_keys=True):
    root = Path(root)
    doc = read(root / "fit.json", pin)
    check_fields(doc, code=model.code(), plan=PLAN, cutoff=cutoff)
    require(set(doc["files"]) == set(ASSETS) - {"fit.json"}, "Incomplete refit")
    for f, sha in doc["files"].items():
        require(digest(root / f) == sha, "Changed refit proof")
    m = model.validate(read(root / "model.json"), cutoff)
    fit = data.before(rows, cutoff)
    require(m["fit_n"] == doc["fit_n"] == len(fit), "Changed actual training population")
    if verify_keys:
        require(data.keys(fit) == (root / "training_keys.jsonl").read_bytes(), "Wrong refit rows")
    population = data.support(rows, cutoff)
    require(
        population == read(root / "support.json")
        and population["by_curve"] == m["curve_counts"]
        and population["latest_available"] == m["latest_available"] <= cutoff,
        "Out-of-time market context",
    )
    journal = lines(root / "training.jsonl")
    require(len(journal) == 1 + PARTS + len(HEADS) + 1, "Incomplete learning log")
    check_fields(
        journal[0],
        phase="start",
        n=len(fit),
        cutoff=iso(cutoff),
        latest_available=iso(m["latest_available"]),
    )
    check_fields(
        journal[-1],
        phase="fitted",
        fit_n=len(fit),
        calibration_n=m["calibration_n"],
        weight_sha256=doc["files"]["model.json"],
    )
    oof = lines(root / "calibration.jsonl")
    require(
        m["calibration_n"] == doc["calibration_n"] == len(oof) == len({r["jetton"] for r in oof}),
        "Lost held-forward observations",
    )
    i = 0
    for j, (start, earlier, current) in enumerate(data.segments(fit), 1):
        p = journal[j]
        check_fields(
            p,
            phase="calibration_segment",
            start=iso(start),
            n_fit=len(earlier),
            n_validation=len(current),
            latest_available=iso(max(r["available"] for r in earlier)),
        )
        pairs = []
        for r in current:
            obs = oof[i]
            i += 1
            check_fields(
                obs,
                **{k: r[k] for k in ("jetton", "period", "t0", "available")},
                cutoff=start,
                targets={k: r[col] for k, col in HEADS.items()},
            )
            require(
                set(obs["raw"]) == set(HEADS) and all(0 <= v <= 1 for v in obs["raw"].values()),
                "Incorrect raw probability",
            )
            pairs.append((obs["raw"]["win"], r["win"]))
        check_fields(p["uncalibrated"], **metrics(pairs))
    require(i == len(oof), "Incorrect calibration tail")
    for j, (key, target) in enumerate(HEADS.items(), PARTS + 1):
        head = m[key]
        cal = head["calibration"]
        positive = sum(r["targets"][key] for r in oof)
        require(
            positive == cal["positives"] and head["train_pos"] == sum(r[target] for r in fit),
            "Target imbalance",
        )
        check_fields(journal[j], phase="mapping", head=key, **cal)
        if min(positive, len(oof) - positive) < 10:
            check_fields(cal, method="identity_too_few", slope=1.0, intercept=0.0)
    q = sorted(
        min(apply_calibration(r["raw"][k], m[k]["calibration"]) for k in ("activity", "win"))
        for r in oof
    )
    require(abs(m["q90"] - q[math.ceil(0.90 * (len(q) - 1))]) <= 1e-12, "Incorrect OOF threshold")
    return m, doc["files"]["model.json"]


def verify_updated(folder):
    folder = Path(folder)
    sources = read(folder / "sources.json")
    rows, verified, cutoff = data.population([r["window"] for r in sources])
    require(verified == sources, "Changed extra windows")
    m, sha = inspect(folder, rows, cutoff)
    require(sha == model.load(folder)[1], "Different incremental weights")
    return dict(
        model_sha256=sha,
        information_cutoff=iso(cutoff),
        fit_n=m["fit_n"],
        added=m["fit_n"] - 14315,
        calibration_n=m["calibration_n"],
        windows=[r["window"] for r in sources],
    )


def reference():
    records = []
    for k, pin in QUOTE.items():
        path = (
            HOME / "walk/release/development_predictions.csv"
            if k == "development"
            else CURRENT / (k + "_predictions.csv")
        )
        require(digest(path) == pin, "Modified original estimates")
        records.extend(table(path))
    return group(records)


def historical(folder=RELEASE, *, local_refit=False):
    from .sizes import load_rows

    root = Path(folder)
    if local_refit:
        require(root.resolve() != RELEASE.resolve(), "Use a separate training directory")
        # A local BLAS implementation can perturb the last decimals. Keep the official release pinned.
        seal = read(root / "seal.json")
        check_fields(seal, plan=PLAN)
        require(
            set(seal["files"]) == {"validation.jsonl", "predictions.jsonl", "fit.json"}
            and not read(root / "sources.json"),
            "Invalid local backtest",
        )
        for key, pin in seal["files"].items():
            path = root / key
            require(
                path.resolve() == root.resolve() / key and digest(path) == pin,
                "Modified local backtest evidence",
            )
        final, weights = model.load(root)
        require(final["cutoff"] == INITIAL, "Different training cutoff")
    else:
        _, weights = frozen(root)
        seal = read(root / "seal.json", LOCK)
    forecasts = group(lines(root / "predictions.jsonl"))
    base = reference()
    source = data.archive()
    strict = group(load_rows(size_nanoton=STAKE))
    inspect(root, source, INITIAL, pin=seal["files"]["fit.json"])
    details = []
    times = {}
    for (day, start, check), score in zip(
        data.folds(source), lines(root / "validation.jsonl"), strict=True
    ):
        dest = root / "history" / day
        require(not read(dest / "sources.json"), "External history in archived model")
        m, sha = inspect(dest, source, start, pin=seal["history"][day])
        subset = []
        for r in check:
            k = r["jetton"]
            p = forecasts.pop(k)
            q = base.pop(k)
            x = strict[k]
            require(x["net_main"] == r["net"] and x["t0"] == r["t0"], "Misaligned price")
            check_fields(
                p,
                cutoff=start,
                day=day,
                period=r["period"],
                model_sha256=sha,
                eligible=r["eligible"],
                **market_scores(m, r),
            )
            subset.append(scored(dict(**r, covered=True, strict=x["strict180"]), p, q))
        details.extend(subset)
        times[day] = assess(subset)
        current = times[day]["models"]["rolling"]["win"]
        check_fields(
            score,
            day=day,
            n=len(check),
            scored=current["n"],
            **{k: v for k, v in current.items() if k != "n"},
        )
    require(
        not forecasts and not base and set(times) == set(seal["history"]),
        "Lost rolling test observations",
    )
    periods = {k: assess([r for r in details if r["period"] == k]) for k in ("development", *SPLITS)}
    folds = [p for k, p in times.items() if k not in SPLITS]
    mean = {
        name: {
            metric: math.fsum(r["models"][name]["win"][metric] for r in folds) / len(folds)
            for metric in ("ap", "log_loss", "brier")
        }
        for name in ("quote", "rolling")
    }
    return dict(
        plan=PLAN,
        seal=digest(root / "seal.json"),
        final_weights=weights,
        periods=periods,
        by_cutoff=times,
        mean=mean,
        note="All studies use previously inspected history. Comparisons are paired on first-minute eligibility. Calendar availability before Dec 28 is assumed. The rolling Oct, Dec 13 and Dec 24 models have distinct cutoffs.",
    ), details


def report(folder=RELEASE, *, write=False, local_refit=False):
    folder = Path(folder)
    card, rows = historical(folder, local_refit=local_refit)
    if write and not (folder / "metrics.json").exists():
        save(folder / "metrics.json", card)
        put(folder / "scores.csv", csv_bytes(rows))
    require(
        card == read(folder / "metrics.json")
        and csv_bytes(rows) == (folder / "scores.csv").read_bytes(),
        "Rolling report mismatch",
    )
    return card


if __name__ == "__main__":
    show(report(write=True))
