"""Descriptive calibration of the displayed chance of positive net payout.

This offline view is not an estimator. It never sets an admission threshold
or pools separate entry clocks. Nulls and empty groups remain explicit.
"""

from __future__ import annotations

import bisect
import gzip
import json
import math
from hashlib import sha256

from tonml.core import read, require

from . import cash_data, grid, grid_replay, partition, portable, shape_study
from .sources import HOME

OUTCOMES = "3c7e830cef4a6807183df31175b75c45d8ddc7812a43fe1d6de651cbbcd4f78a"
MATCHED = "73212e76d9d1aece250d4400da0c07d0251232950e522e232fd7a5cc4c3a533f"
CASH_LATE = "2ae44edf1b55128a1c84bcc30b782902b262ab1a50ec8e1fcc9a6f1cbabe669b"
BREAKS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50)
SIZES = tuple(map(str, partition.SIZES))


def band(p):
    require(
        type(p) in (float, int) and math.isfinite(p) and 0 <= p <= 1,
        "Invalid probability",
    )
    return bisect.bisect_right(BREAKS, p)


def stats(pairs):
    n = len(pairs)
    hits = sum(roi > 0 for _, roi in pairs)
    return {
        "n": n,
        "positive": hits,
        "observed": hits / n if n else None,
        "forecast": math.fsum(p for p, _ in pairs) / n if n else None,
        "brier": math.fsum((p - int(roi > 0)) ** 2 for p, roi in pairs) / n
        if n
        else None,
        "mean_capped_roi": math.fsum(roi for _, roi in pairs) / n if n else None,
    }


def table(points):
    slots = [[] for _ in range(len(BREAKS) + 1)]
    hidden = []
    for p, roi, visible in points:
        require(
            math.isfinite(roi) and roi <= 1 and type(visible) is bool,
            "Invalid calibration point",
        )
        index = band(p)
        if visible:
            slots[index].append((p, roi))
        else:
            hidden.append((p, roi))
    available = [p for bucket in slots for p in bucket]
    n = len(available)
    base = stats(available)
    rows = []
    for l, r, values in zip((0, *BREAKS), (*BREAKS, 1), slots, strict=True):
        rows.append({"lo": l, "hi": r, **stats(values)})
    error = math.fsum(
        abs(b["positive"] - b["forecast"] * b["n"]) for b in rows if b["n"]
    )
    return {
        "displayed": base,
        "hidden_inconsistent": len(hidden),
        "all": stats(available + hidden),
        "ece": error / n if n else None,
        "bins": rows,
    }


def ap(pairs):
    """Non-interpolated average precision. Each distinct score is one threshold."""
    by_score = {}
    for p, y in pairs:
        band(p)
        require(type(y) is bool, "Invalid binary event")
        cell = by_score.setdefault(p, [0, 0])
        cell[0] += 1
        cell[1] += int(y)
    n = positive = 0
    contributions = []
    for p in sorted(by_score, reverse=True):
        count, hits = by_score[p]
        n += count
        positive += hits
        contributions.append(hits * (positive / n))
    return math.fsum(contributions) / positive if positive else None


def skill(points, reference_n):
    """Compare every available simulation, including guard-hidden estimates."""
    n = len(points)
    require(n > 0 and reference_n > 0, "Empty skill sample")
    model = [(p, roi > 0) for p, roi, ref in points]
    ref = [(ref, roi > 0) for p, roi, ref in points]

    def score(pairs):
        return math.fsum((p - y) ** 2 for p, y in pairs) / n

    loss = score(model)
    base = score(ref)
    rate = sum(y for _, y in model) / n
    return {
        "n": n,
        "reference_n": reference_n,
        "reference_mean": math.fsum(p for p, y in ref) / n,
        "reference_brier": base,
        "model_brier": loss,
        "brier_skill": 1 - loss / base if base else None,
        "always_zero_brier": rate,
        "always_zero_skill": 1 - loss / rate if rate else None,
        "average_precision": ap(model),
        "reference_ap": ap(ref),
        "observed": rate,
        "includes_guard_hidden": True,
    }


def _earlier_rates():
    # Match the pre-existing fee-only arm of cash_scores.components. No feature
    # or coefficient is fitted using a label from the later assessment group.
    fit, atoms = cash_data.model()
    n = {}
    rates = {}
    for k in SIZES:
        n[k] = len(atoms[k])
        totals = {}
        for fee, _, net, _ in atoms[k]:
            c = totals.setdefault(fee, [0, 0])
            c[0] += 1
            c[1] += int(net > 0)
        pool = sum(v for _, v in totals.values()) / n[k]
        strength = cash_data.curve.STRENGTH
        rates[k] = {
            fee: (v + strength * pool) / (c + strength)
            for fee, (c, v) in totals.items()
        }
        rates[k][None] = pool
    raw = (HOME / "cash15/late.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == CASH_LATE, "Wrong alternate view")
    data = json.loads(gzip.decompress(raw))
    indexed = {(r["id"], SIZES[r["j"]]): r for r in data["rows"]}
    require(
        len(indexed) == len(data["rows"]) == 2008
        and fit["latest"] <= fit["cutoff"] <= min(r["t"] for r in indexed.values())
        and data["model"] == cash_data.PIN
        and not data["execution_allowed"],
        "Training chronology or sample mismatch",
    )
    return n, rates, indexed


def early():
    count, rows, key = shape_study.archive("late")
    require(key == shape_study.LATE and count == 503, "Unknown late cohort")
    buckets = {k: [] for k in SIZES}
    pairs = {k: [] for k in SIZES}
    n, rates, indexed = _earlier_rates()
    for launch, stake, _, outcome, values, _ in rows:
        item = portable.profile(values, stake)
        k = str(stake)
        row = indexed.pop((launch, k))
        require(
            outcome[4] == (outcome[0] > 0) == (row["net"] > 0)
            and min(1.0, row["net"] / stake) == outcome[0]
            and row["plus"] == item["p_stressed_positive"],
            "Age 15 target",
        )
        ref = rates[k].get(row["fee"], rates[k][None])
        pairs[k].append((item["p_stressed_positive"], outcome[0], ref))
        buckets[str(stake)].append(
            (item["p_stressed_positive"], outcome[0], item["marginals_consistent"])
        )
    report = {k: table(v) for k, v in buckets.items()}
    require(not indexed, "Unpaired launch")
    for k in SIZES:
        report[k]["skill"] = skill(pairs[k], n[k])
    avg = math.fsum(b["all"]["brier"] for b in report.values()) / len(report)
    check = read(HOME / "late.json")["statistics"]
    require(
        all(b["all"]["n"] == check["active"] == 502 for b in report.values())
        and abs(avg - check["plus"]["loss"]["positive"]) < 1e-10,
        "Early score mismatch",
    )
    return report


def late():
    raw = (HOME / "distribution/outcomes.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == OUTCOMES, "Payout sample")
    states = json.loads(gzip.decompress(raw))["states"]
    train, test = grid_replay.inputs()
    prior = {
        k: sum(y[j][0][0] for _, y in train) / len(train) for j, k in enumerate(SIZES)
    }
    model, _ = grid.load()
    buckets = {k: [] for k in SIZES}
    for (x, y), outcome in zip(test, states, strict=True):
        forecasts = partition.view(model, x)
        for k, masks, (net, encoded) in zip(SIZES, y, outcome, strict=True):
            flags = [(encoded >> i) & 1 for i in range(len(partition.FIELDS))]
            require(flags == masks[0] and flags[0] == (net > 0), "Age 80 target")
            buckets[k].append((forecasts[k]["positive"], min(net / int(k), 1.0), True))
    require(len(states) == 606, "Late size")
    result = {k: table(v) for k, v in buckets.items()}
    for k, points in buckets.items():
        result[k]["skill"] = skill([(p, r, prior[k]) for p, r, _ in points], len(train))
    return result


def matched():
    panel = read(HOME / "clock80/report.json", MATCHED)
    require(
        panel["n_test"] == 606
        and panel["n_train"] == 847
        and not (
            panel["execution_allowed"]
            or panel["promotion"]
            or panel["training_on_test"]
        ),
        "Different matched cohort",
    )
    return {
        "clock": [85, 245],
        "eligibility_at": 80,
        "early_cohort_known_at_15": False,
        "arms": panel["arms"],
        "n": panel["n_test"],
        "same_tape": panel["slices"]["unchanged"]["n"],
        "more_trades": panel["slices"]["new_trades"]["n"],
        "differences_vs_grid": panel["vs_grid"],
        "historical_only": True,
        "execution_allowed": False,
    }


def report():
    return {
        "matched": matched(),
        "age15": early(),
        "age80": late(),
        "target": "positive_conservative_payout",
        "skill_reference": {
            "age15": "Earlier same-stake and fee rate with 12 pseudo-observations from the pooled training rate",
            "age80": "Same-stake pre-entry frequency among the earlier 847 launches",
            "skill": "1 - model_brier / reference_brier; all available estimates, including hidden rows",
            "ap": "Non-interpolated average precision with tied scores grouped",
        },
        "interval": "[lo,hi) with 1 included in the last bin",
        "descriptive_only": True,
        "samples_may_overlap": True,
        "used_in_policy": False,
        "execution_allowed": False,
        "trading_signal": False,
        "network_requests": 0,
    }


def describe(q):
    yield "Проверка прогноза чистого плюса для 1 TON · в JSON доступны все четыре суммы."
    for clock, name in (
        ("age15", "Срез +15 с · 29 декабря – 1 января, несколько тарифов"),
        ("age80", "Срез +80 с · 28–31 декабря, тариф 3%"),
    ):
        v = q[clock]["1000000000"]
        yield f"{name} · доступно {v['displayed']['n']}."
        yield "    Прогноз       В плюсе     Средний прогноз     Доля плюсов     Средний ROI*"
        for b in v["bins"]:
            span = f"{b['lo']:.0%}–{b['hi']:.0%}"
            n = b["n"]
            if not n:
                yield f"  {span:>10}       нет примеров"
                continue
            hits = f"{b['positive']}/{n}"
            yield f"  {span:>10}      {hits:>8}            {b['forecast']:7.2%}          {b['observed']:7.2%}         {b['mean_capped_roi']:+8.2%}"
        skill_data = v["skill"]
        basis = "ставка и комиссия" if clock == "age15" else "ставка при комиссии 3%"
        yield f"  Ориентир · частота на обучении ({basis}, {skill_data['reference_n']} примеров)."
        skill_value = skill_data["brier_skill"]
        diff = "ниже" if skill_value > 0 else "выше"
        relative = (
            f"Ошибка модели {diff} на {abs(skill_value):.2%}." if skill_value else ""
        )
        yield f"  Брайер модели {skill_data['model_brier']:.6f}, ориентира {skill_data['reference_brier']:.6f}. {relative}".rstrip()
        yield f"  Средняя точность ранжирования (AP) {skill_data['average_precision']:.2%}, у ориентира {skill_data['reference_ap']:.2%}."
    yield "Левая граница включена. Верхний диапазон включает 100%. ROI* ограничен сверху на +100%."
    yield "Срезы охватывают разные, частично совпадающие запуски. Складывать их нельзя."
    yield "Показаны архивные частоты без подбора порога. Редкие оценки могут оказаться ненадёжными."
    same = q["matched"]
    k = "1000000000"
    loss = {a: values["by_nanoton"][k]["brier"] for a, values in same["arms"].items()}
    yield ""
    yield f"Один и тот же сценарий на {same['n']} запусках · 1 TON · вход +85 с, выход +245 с."
    yield f"Брайер по первым 15 с {loss['first15']:.6f}, по 80 с {loss['grid80']:.6f}, с дополнительным разделением адресов {loss['address80']:.6f}."
    yield f"Новые сделки между срезами у {same['more_trades']} запусков. Выборка определена на +80 с."
    yield "Для этой проверки ранняя модель обучена отдельно. Отбор токенов на +15 с по ней не проверялся."
