"""Audit historical forecast matrices. Never combine several stakes into more launches."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import random
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from . import ladder
from . import price as p
from . import price_data as ds
from . import scenario_curve as curve
from .core import TON, digest, encode, put, read, require, save
from .window_report import metrics


def unzip(path, limit):
    with gzip.open(path, "rb") as fp:
        raw = fp.read(limit + 1)
    require(len(raw) <= limit, "Oversized archive")
    return raw


def fit_files(root, tag):
    folder = root / "fits" / tag
    doc = read(folder / "fit.json")
    require(
        doc["plan"] == p.PLAN
        and doc["version"] == tag
        and digest(folder / "training.jsonl") == doc["training_sha256"],
        "Unmatched fit or training log",
    )
    b = unzip(folder / "forest.json.gz", p.LIMIT)
    require(sha256(b).hexdigest() == doc["release"]["model_sha256"], "Wrong forest")
    model = p.validate(json.loads(b))
    require(
        model["version"] == tag
        and model["fit_n"] == doc["release"]["n"]
        and sha256(encode(model["trees"])).hexdigest() == doc["release"]["forest_sha256"],
        "Invalid model metadata",
    )
    raw = unzip(folder / "predictions.csv.gz", 20000000)
    require(sha256(raw).hexdigest() == doc["predictions_sha256"], "Wrong held-forward probabilities")
    return doc, model, raw


def validate_fold(rows, cutoff, actual):
    fit = ds.samples(rows, cutoff)
    check = ds.report_fit(fit, cutoff)
    require(all(actual[k] == v for k, v in check.items()), "Training timeline or membership changed")
    for k in ds.DETAILS:
        prior = (sum(r["y"][k] for r in fit) + 0.5) / (len(fit) + 1)
        require(actual["prior"][k] == prior, "Wrong training prior")
    return fit


def trials(root, tag):
    doc, model, raw = fit_files(root, tag)
    rows = ds.load(tag)
    require(ds.signature(rows) == doc["data_sha256"], "Training inputs changed")
    final = ds.samples(rows, p.CUTOFF)
    require(
        all(doc["release"][k] == v for k, v in ds.report_fit(final, p.CUTOFF).items()),
        "Final fit mismatch",
    )
    for obs, s in zip(final, model["support"], strict=True):
        require(
            obs["state"] == s["state"]
            and obs["x"]["available"] == s["available"]
            and all(obs["path"][k] == v for k, v in s["path"].items()),
            "Changed distribution reference",
        )
    reader = csv.reader(io.StringIO(raw.decode()))
    require(next(reader) == ["period", "jetton", "t0", *ds.DETAILS], "Changed target columns")
    results = {}
    for name, start, test in ds.validation(rows):
        meta = doc["checks"][name]
        validate_fold(rows, start, meta)
        require(len(test) == meta["test_n"], "Different test size")
        here = []
        for t in test:
            line = next(reader, [])
            require(line[:3] == [name, t["x"]["jetton"], str(t["x"]["t0"])], "Forecasts not aligned")
            prob = dict(zip(ds.DETAILS, map(float, line[3:]), strict=True))
            require(all(0 < z < 1 for z in prob.values()), "Invalid probabilities")
            for size in p.SIZES:
                y = [prob[p.column(size, k)] for k in p.LEVELS]
                require(y == sorted(y, reverse=True), "Reversed net levels")
            for label, _ in p.OUTPUT:
                y = [prob[label + "_" + str(k)] for k in p.PRICES]
                require(y == sorted(y, reverse=True), "Reversed price levels")
            require(
                all(prob[f"peak_{level}"] >= prob[f"final_{level}"] for level in p.PRICES),
                "Inconsistent price levels",
            )
            here.append(
                dict(
                    jetton=t["x"]["jetton"],
                    t0=t["x"]["t0"],
                    y=t["y"],
                    p=prob,
                    prior=meta["prior"],
                    blocked=tuple(int(not curve.eligible(t["state"], s)) for s in p.SIZES),
                )
            )
        results[name] = here
    require(
        next(reader, None) is None and len(results) == len(doc["checks"]), "Extra predictions or fits"
    )
    return results, doc


def attach_ladder(folds):
    src = ladder.BASE / "scores.csv.gz"
    require(digest(src) == ladder.release()[1]["files"][src.name], "Different reference ladder")
    by = {r["jetton"]: (k, r) for k, v in folds.items() for r in v}
    seen = set()
    with gzip.open(src, "rt", newline="") as s:
        for record in csv.DictReader(s):
            if int(record["size_nanoton"]) != TON:
                continue
            key = record["jetton"]
            period, r = by[key]
            require(
                key not in seen and record["period"] == period and int(record["t0"]) == r["t0"],
                "Unpaired ordinal forecast",
            )
            seen.add(key)
            r["ladder"] = {}
            for level in p.LEVELS:
                cols = p.column(TON, level)
                require(int(record[f"y_{level}"]) == r["y"][cols], "Different return definition")
                r["ladder"][cols] = float(record[f"p_{level}"])
    require(seen == set(by), "Missing ladder records")


def summary(rows, key, cols):
    m = {k: metrics([(r[key][k], r["y"][k]) for r in rows]) for k in cols}

    def loss(group):
        return fmean(m[k]["log_loss"] for k in group)

    return dict(
        n=len(rows),
        levels=m,
        net_log_loss=loss(ds.PRIMARY),
        price_log_loss=loss(ds.BARRIERS) if set(ds.BARRIERS).issubset(cols) else None,
    )


def individual(r, key, cols):
    return math.fsum(-math.log(r[key][k] if r["y"][k] else 1 - r[key][k]) for k in cols) / len(cols)


def paired(rows, other, first="p", second="p", cols=ds.PRIMARY):
    """Fixed 3-day UTC bins. Draw paired bins; preserve all levels and stake choices."""
    groups = defaultdict(list)
    for r, s in zip(rows, other, strict=True):
        require(
            (r["t0"], r["jetton"], r["y"]) == (s["t0"], s["jetton"], s["y"]), "Mismatched paired launch"
        )
        groups[r["t0"] // 259200].append(individual(r, first, cols) - individual(s, second, cols))
    pairs = [(len(v), math.fsum(v)) for v in groups.values()]
    n = sum(cnt for cnt, _ in pairs)
    mean = math.fsum(d for _, d in pairs) / n
    rng = random.Random(28122026)
    draws = []
    for _ in range(2000):
        sample = rng.choices(pairs, k=len(pairs))
        draws.append(math.fsum(d for _, d in sample) / sum(cnt for cnt, _ in sample))
    draws.sort()
    return dict(n=n, groups=len(pairs), delta=mean, q025=draws[49], q975=draws[1949])


def evaluate(folds):
    attach_ladder(folds)
    all_rows = [r for group in folds.values() for r in group]
    require(len(all_rows) == 9886, "Incorrect number of historical checks")
    windows = {k: summary(rows, "p", ds.DETAILS) for k, rows in folds.items()}
    blocks = list(windows.values())[:4]
    early = {key: fmean(r[key] for r in blocks) for key in ("net_log_loss", "price_log_loss")}
    return dict(
        windows=windows,
        early=early,
        all=summary(all_rows, "p", ds.DETAILS),
        blocked={str(s): sum(r["blocked"][i] for r in all_rows) for i, s in enumerate(p.SIZES)},
        prior=summary(all_rows, "prior", ds.DETAILS),
        ladder=summary(all_rows, "ladder", [p.column(TON, k) for k in p.LEVELS]),
        paired_prior=paired(all_rows, all_rows, second="prior"),
        paired_ladder=paired(all_rows, all_rows, second="ladder"),
        paired_price_prior=paired(all_rows, all_rows, second="prior", cols=ds.BARRIERS),
    )


def choose(cards, early_folds):
    require(len(early_folds) == len(set(early_folds)) == 4, "Four distinct development folds required")
    a = cards["current"]
    b = cards["plus_all"]
    decisions = {
        "early_net": b["early"]["net_log_loss"] < a["early"]["net_log_loss"],
        "folds": sum(
            b["windows"][k]["net_log_loss"] < a["windows"][k]["net_log_loss"] for k in early_folds
        )
        >= 3,
        "price": b["early"]["price_log_loss"] <= a["early"]["price_log_loss"],
        "autumn": b["windows"]["later"]["net_log_loss"] < a["windows"]["later"]["net_log_loss"],
    }
    return ("plus_all" if all(decisions.values()) else "current"), decisions


def compare(root):
    p.design()
    base_rows = None
    checks = {}
    reports = {}
    transfer = {}
    for tag in p.TAGS:
        folds, doc = trials(root, tag)
        checks[tag] = dict(
            fit=digest(root / "fits" / tag / "fit.json"),
            model=doc["release"]["model_sha256"],
            domains=doc["release"]["domains"],
        )
        reports[tag] = evaluate(folds)
        all_rows = [r for group in folds.values() for r in group]
        if base_rows is None:
            base_rows = all_rows
            early = list(folds)[:4]
        else:
            transfer[tag] = dict(
                net=paired(all_rows, base_rows), price=paired(all_rows, base_rows, cols=ds.BARRIERS)
            )
    selected, rules = choose(reports, early)
    return dict(
        plan=p.PLAN,
        checks=checks,
        reports=reports,
        transfer=transfer,
        selected=selected,
        rules=rules,
        note="Historical probability diagnostics. No sale, fill, profit or on-time access demonstrated.",
    )


def deliver(root=p.BASE, *, build=False):
    import tempfile

    card = compare(root)
    tag = card["selected"]
    meta = card["checks"][tag]
    report = encode(card, pretty=True)
    doc = dict(
        plan=p.PLAN,
        report_sha256=sha256(report).hexdigest(),
        selected=tag,
        model_sha256=meta["model"],
        fit_n=sum(meta["domains"].values()),
        rules=card["rules"],
        execution_allowed=False,
    )
    bundle = root / "release"
    if build:
        require(not bundle.exists(), "Release exists already")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp) / "artifact"
            folder.mkdir()
            put(folder / "report.json", report)
            put(folder / "forest.json.gz", (root / "fits" / tag / "forest.json.gz").read_bytes())
            save(folder / "release.json", doc)
            p.load(folder)
            folder.rename(bundle)
    require(
        read(bundle / "release.json") == doc and (bundle / "report.json").read_bytes() == report,
        "Report differs",
    )
    p.load(None if root == p.BASE and p.FROZEN else bundle)
    return card


def show(card):
    print("Сравнение на одних и тех же 9 886 запусках. Ошибка log loss, меньше лучше.")
    print("Обучение                    Доходность 1 TON   Цена     Доп. примеров")
    for tag, r in card["reports"].items():
        extra = sum(v for k, v in card["checks"][tag]["domains"].items() if k != "v31")
        print(
            f"{tag:25s}   {r['all']['net_log_loss']:.6f}    {r['all']['price_log_loss']:.6f}   {extra:7d}"
        )
    report = card["reports"][card["selected"]]
    print(f"Модель по порогам ladder     {report['ladder']['net_log_loss']:.6f}")
    print(
        f"Частота на истории           {report['prior']['net_log_loss']:.6f}    {report['prior']['price_log_loss']:.6f}"
    )
    print("Выбранная по зафиксированному правилу версия", card["selected"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=p.BASE)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    card = deliver(args.root, build=args.build)
    show(card)
    print("Release digest", digest(args.root / "release/release.json"))


if __name__ == "__main__":
    main()
