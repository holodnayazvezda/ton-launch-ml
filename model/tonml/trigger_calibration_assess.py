"""Evaluate sequential recalibration against identical sealed R1 labels."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random

from . import trigger_calibration as study
from .core import END, encode, read, require
from .impact_assess import calibration
from .price_assess import unzip
from .window_report import metrics, num

TAGS = (study.REF, *study.CANDIDATES)
GOAL = 2


def archive(*, include_controls=False):
    base = study.base
    folder, seal = base.release()
    payload = unzip(folder / "scores.csv.gz", 15_000_000)
    require(
        sha256(payload).hexdigest() == seal["scores"] == study.design()["input_scores"],
        "Archived forecasts differ from the fixed release",
    )
    output = []
    originals = {}
    for r in csv.DictReader(io.StringIO(payload.decode())):
        outcome, at = int(r["klass"]), int(r["t0"])
        require(
            0 <= outcome < base.v.K and int(r["cutoff"]) <= at < base.pn.domain.FINAL,
            "Invalid archived forecast clock",
        )
        actual = base.v.MATRIX[outcome]
        require(tuple(int(r[k]) for k in study.ENDPOINTS) == actual, "Inconsistent target")
        low, high = (int(r[k]) if r[k] else None for k in ("low", "high"))
        blocked = r["blocked"] == "True"
        require(
            r["blocked"] in ("True", "False")
            and (not blocked or outcome < 2)
            and base.v.label(dict(low_nt=low, high_nt=high, status=r["evidence"])) == outcome,
            "Changed cash evidence",
        )
        p = tuple(float(r["tree_" + k]) for k in study.ENDPOINTS)
        require(
            all(0 <= v <= 1 for v in p)
            and p[2] + p[6] + p[7] <= 1 + 1e-12
            and (not blocked or p[2] == 0),
            "Invalid baseline probability",
        )
        output.append(
            study.Observation(r["key"], at, r["creator"], r["period"], outcome, blocked, p, low, high)
        )
        if include_controls:
            originals[r["key"]] = {
                tag: tuple(float(r[tag + "_" + k]) for k in study.ENDPOINTS) for tag in base.TAGS
            }
    require(
        len({x.key for x in output}) == len(output) == 9886
        and sum(x.actual[GOAL] for x in output) == 89
        and all(a.time <= b.time for a, b in zip(output, output[1:])),
        "Unexpected benchmark",
    )
    return (output, originals) if include_controls else output


def predictions(rows):
    previous_day = None
    known_count = 0
    history = None
    for row in rows:
        day = row.time // study.DAY * study.DAY
        if day != previous_day:
            while known_count < len(rows) and rows[known_count].time + END <= day:
                known_count += 1
            previous_day = day
            history = study.calibrate(rows[:known_count], day)
        rates = {study.REF: row.rates}
        rates.update(
            {
                tag: study.adjusted(row.rates, x["offset"], row.blocked)
                for tag, x in history["candidates"].items()
            }
        )
        yield row, rates, history


def loss(p, y):
    return -math.log(max(1e-15, p if y else 1 - p))


def scores(rows, field=GOAL, tags=TAGS):
    result = {}
    for model in tags:
        pairs = [(p[model][field], x.actual[field]) for x, p, _ in rows]
        m = metrics(pairs)
        if m["positive"] in (0, len(pairs)):
            m["ap"] = None
        result[model] = dict(expected=math.fsum(p for p, _ in pairs), **m)
    return result


def selection(rows):
    greatest_lower = max((x.low for x in rows if x.low is not None), default=None)
    creators = Counter(x.issuer for x in rows)
    hit_creators = Counter(x.issuer for x in rows if x.actual[GOAL])
    finite_total = [sum(v for x in rows if (v := getattr(x, k)) is not None) for k in ("low", "high")]
    return dict(
        n=len(rows),
        hits=sum(hit_creators.values()),
        hit_issuers=len(hit_creators),
        most_hits_one_issuer=max(hit_creators.values(), default=0),
        top_issuer_count=max(creators.values(), default=0),
        issuers=len(creators),
        days=len({x.time // study.DAY for x in rows}),
        refused=sum(x.outcome == 0 for x in rows),
        unknown=sum(x.outcome == 1 for x in rows),
        severe=sum(x.actual[4] for x in rows),
        possible_severe=sum(x.actual[5] for x in rows),
        finite_bound_nanoton=finite_total,
        lower_without_best=finite_total[0] - greatest_lower if greatest_lower is not None else None,
    )


def top(rows, tag, count):
    selected = sorted(rows, key=lambda a: (-a[1][tag][GOAL], a[0].key))[:count]
    return selection([r for r, _, _ in selected])


def stream(rows, tag):
    selected, occupied, creator_day = [], -1, set()
    for x, p, _ in sorted(rows, key=lambda z: (z[0].time, z[0].key)):
        # Pessimistically reserve the slot through t=245, even on early exits and refusals.
        day = (x.time + 60) // study.DAY
        key = (day, x.issuer)
        if x.blocked or x.time + 60 <= occupied or key in creator_day or p[tag][GOAL] < 0.05:
            continue
        selected.append(x)
        occupied = x.time + 245
        creator_day.add(key)
    return selection(selected)


def paired(rows, tag, group):
    grouped = defaultdict(list)
    for x, p, _ in rows:
        y = x.actual[GOAL]
        grouped[group(x)].append(loss(p[tag][GOAL], y) - loss(p[study.REF][GOAL], y))
    blocks = [(len(b), math.fsum(b)) for _, b in sorted(grouped.items())]
    n = len(rows)
    total = math.fsum(s for _, s in blocks)
    rng = Random(28122026)
    choices = rng.choices
    samples = []
    for _ in range(2000):
        sampled = choices(blocks, k=len(blocks))
        samples.append(math.fsum(s for _, s in sampled) / sum(k for k, _ in sampled))
    samples.sort()
    leave = [(total - s) / (n - k) for k, s in blocks if k < n]
    return dict(
        delta=total / n,
        groups=len(blocks),
        q025=samples[49],
        q975=samples[1949],
        upper_1_minus_alpha_over_three=samples[math.ceil(2000 * (1 - 0.05 / 3)) - 1],
        leave_one_min=min(leave),
        leave_one_max=max(leave),
    )


def evaluate(rows, *, tags=TAGS, plan=study.PLAN):
    reference = study.base.report()
    full = scores(rows, tags=tags)
    dec = [v for v in rows if v[0].period.startswith("dec")]
    periods = {
        tag: scores([v for v in rows if v[0].period == tag], tags=tags) for tag in reference["by_period"]
    }
    december = scores(dec, tags=tags)
    end_scores = {study.ENDPOINTS[i]: scores(rows, i, tags=tags) for i in range(len(study.ENDPOINTS))}
    actual = full[study.REF]["positive"]
    mean_six = {
        tag: math.fsum(end_scores[k][tag]["log_loss"] for k in study.ENDPOINTS[:6]) / 6 for tag in tags
    }
    require(
        abs(
            reference["summary"]["models"]["tree"]["events"][study.GOAL]["log_loss"]
            - full[study.REF]["log_loss"]
        )
        < 1e-12,
        "R1 baseline mismatch",
    )
    tests = {}
    ref = full[study.REF]
    for tag in tags[1:]:
        days = paired(rows, tag, lambda x: x.time // (3 * study.DAY))
        issuers = paired(rows, tag, lambda x: x.issuer)
        alt = full[tag]
        wins = sum(s[tag]["log_loss"] < s[study.REF]["log_loss"] for s in periods.values())
        checks = dict(
            log_loss=alt["log_loss"] < ref["log_loss"],
            brier=alt["brier"] < ref["brier"],
            expected_error=abs(alt["expected"] - actual) < abs(ref["expected"] - actual),
            time_blocks=days["upper_1_minus_alpha_over_three"] < 0,
            issuers=issuers["upper_1_minus_alpha_over_three"] < 0,
            periods=wins >= 4,
            december=december[tag]["log_loss"] < december[study.REF]["log_loss"],
            mean_six=mean_six[tag] <= mean_six[study.REF],
            ap=alt["ap"] >= ref["ap"],
        )
        tests[tag] = dict(
            passed=all(checks.values()), checks=checks, wins=wins, time_blocks=days, issuers=issuers
        )
    return dict(
        plan=plan,
        model=study.base.SEAL,
        execution_allowed=False,
        hypothetical=True,
        eligible_for_prospective=[k for k, v in tests.items() if v["passed"]],
        overall=full,
        december=december,
        periods=periods,
        by_endpoint=end_scores,
        mean_six=mean_six,
        calibration={
            tag: calibration([(p[tag][GOAL], x.actual[GOAL]) for x, p, _ in rows]) for tag in tags
        },
        descriptive_top={str(n): {t: top(rows, t, n) for t in tags} for n in (99, 495)},
        one_slot={t: stream(rows, t) for t in tags},
        comparison=tests,
    )


def log_bytes(rows, tags=TAGS):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "key",
            "t0",
            "period",
            "creator",
            "observed",
            "cutoff",
            "latest_available",
            *(tag + "_up20_low" for tag in tags),
        ]
    )
    for x, p, card in rows:
        writer.writerow(
            [
                x.key,
                x.time,
                x.period,
                x.issuer,
                x.actual[GOAL],
                card["cutoff"],
                card["latest_available"],
                *(p[t][GOAL] for t in tags),
            ]
        )
    return buf.getvalue().encode()


def deliver(out, *, build=False):
    out = out.resolve()
    data = archive()
    preds = list(predictions(data))
    report = evaluate(preds)
    final = study.calibrate(data, study.base.pn.domain.FINAL)
    final.update(
        model=study.base.SEAL,
        source=study.design()["input_scores"],
        historical_eligible=report["eligible_for_prospective"],
    )
    raw = log_bytes(preds)
    seal = dict(
        plan=study.PLAN,
        baseline=study.base.SEAL,
        report=sha256(encode(report, pretty=True)).hexdigest(),
        snapshot=sha256(encode(final, pretty=True)).hexdigest(),
        scores=sha256(raw).hexdigest(),
        execution_allowed=False,
    )
    if build:
        out.mkdir(parents=True, exist_ok=True)
        for name, value in (("report.json", report), ("snapshot.json", final), ("seal.json", seal)):
            with (out / name).open("xb") as file:
                file.write(encode(value, pretty=True))
        with (out / "scores.csv.gz").open("xb") as file:
            file.write(gzip.compress(raw, compresslevel=5, mtime=0))
    require(
        read(out / "seal.json") == seal
        and read(out / "report.json", seal["report"]) == report
        and read(out / "snapshot.json", seal["snapshot"]) == final
        and unzip(out / "scores.csv.gz", 15_000_000) == raw,
        "Calibration replay differs",
    )
    return report


def show(report):
    print("Ранний выход, нижняя граница +20%, прогнозы R1")
    print("Модель               Log loss    Brier        AP    Ожидалось   Случилось")
    for tag, r in report["overall"].items():
        print(
            f"{tag:<18} {num(r['log_loss'], 6):>9} {num(r['brier'], 6):>9} "
            f"{num(r['ap'], 5):>9} {r['expected']:10.2f} {r['positive']:10}"
        )
    for tag, c in report["comparison"].items():
        b = c["time_blocks"]
        print(
            tag,
            "Δ",
            num(b["delta"], 6),
            "UTC 95%",
            [round(b[k], 6) for k in ("q025", "q975")],
            "периодов лучше",
            c["wins"],
            "декабрь",
            num(report["december"][tag]["log_loss"], 6),
            "критерии не пройдены",
            [k for k, v in c["checks"].items() if not v],
        )
    print("Кандидаты для новых данных", report["eligible_for_prospective"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--build", action="store_true")
    opts.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=study.BASE)
    args = parser.parse_args()
    if args.build or args.verify:
        result = deliver(args.out, build=args.build)
    else:
        card = read(args.out / "seal.json")
        require(card["plan"] == study.PLAN and card["baseline"] == study.base.SEAL, "Incorrect report")
        result = read(args.out / "report.json", card["report"])
    show(result)


if __name__ == "__main__":
    main()
