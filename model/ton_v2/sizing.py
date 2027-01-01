"""Paired checks of stake selection with the candidate set fixed. No portfolio rebalancing."""

from __future__ import annotations

from collections import Counter, defaultdict
from random import Random
from statistics import fmean

from tonml.core import require

from . import market as m

SAMPLES = 4000
SEED = 31122026


def cluster_interval(diff, blocks):
    groups = defaultdict(list)
    for value, key in zip(diff, blocks, strict=True):
        groups[key].append(value)
    pairs = [(sum(v), len(v)) for v in groups.values()]
    n = len(pairs)
    require(n >= 2, "Need at least two clusters")
    rng = Random(SEED)
    draws = []
    for _ in range(SAMPLES):
        total = count = 0
        for value, size in rng.choices(pairs, k=n):
            total += value
            count += size
        draws.append(total / count)
    draws.sort()
    return {
        "groups": n,
        "interval": [draws[SAMPLES // 40 - 1], draws[SAMPLES - SAMPLES // 40 - 1]],
    }


def point(outcome, amount):
    _, pay, status = outcome
    return (
        min(pay / int(amount), 1.0),
        pay > 0,
        pay * 5 <= -int(amount),
        status == 0,
        status == 1,
    )


def summarize(data):
    value, green, loss, miss, unknown = zip(*data, strict=True)
    return {
        "n": len(data),
        "mean_capped_roi": fmean(value),
        "positive": sum(green),
        "loss20": sum(loss),
        "miss": sum(miss),
        "unknown": sum(unknown),
    }


def compare(rows, truth):
    # Include every watch with all four open profiles, including refusals and unknown exits.
    candidates = [
        (token, issuer, choice[0])
        for token, issuer, _, _, choice, _ in rows
        if choice and choice[1] > 0
    ]
    common = [
        (token, issuer, amt)
        for token, issuer, amt in candidates
        if set(truth[token]) == set(m.KEYS)
    ]
    require(
        common and len({r[0] for r in common}) == len(common),
        "No comparable observations",
    )
    selected = [point(truth[t][a], a) for t, _, a in common]
    fixed = {key: [point(truth[t][key], key) for t, _, _ in common] for key in m.KEYS}
    largest = m.KEYS[-1]
    diff = [a[0] - b[0] for a, b in zip(selected, fixed[largest], strict=True)]
    # A repeated issuer remains in one bootstrap block even across different days.
    owners = [i for _, i, _ in common]
    times = {r[0]: r[2] for r in rows}
    weeks = [(times[t] // m.DAY + 3) // 7 for t, _, _ in common]
    return {
        "considered": len(candidates),
        "kept": len(common),
        "selected_by_amount": dict(Counter(a for _, _, a in common)),
        "selected": summarize(selected),
        "fixed": {a: summarize(v) for a, v in fixed.items()},
        "paired_vs_largest": {
            "amount": int(largest),
            "roi_diff": fmean(diff),
            "better": sum(v > 0 for v in diff),
            "worse": sum(v < 0 for v in diff),
            "tied": sum(v == 0 for v in diff),
            "by_issuer": cluster_interval(diff, owners),
            "by_week": cluster_interval(diff, weeks),
            "draws": SAMPLES,
            "seed": SEED,
        },
    }


def human(matched):
    yield f"Выбор суммы на одних и тех же запусках. Все суммы доступны у {matched['kept']} из {matched['considered']} кандидатов."
    yield "      Вход     Средний ROI    В плюсе    Потеря ≥20%   Отказы"
    for key in ("selected", *m.KEYS):
        r = matched["selected"] if key == "selected" else matched["fixed"][key]
        name = "По модели" if key == "selected" else f"{int(key) / 1e9:g} TON"
        yield f" {name:>10}{r['mean_capped_roi']:+16.2%}{r['positive']:11d}{r['loss20']:15d}{r['miss']:9d}"
    pair = matched["paired_vs_largest"]
    yield f"Разница с 2 TON {100 * pair['roi_diff']:+.3f} п.п. Лучше — {pair['better']}, хуже — {pair['worse']}, одинаково — {pair['tied']}."
    for key, label in (("by_issuer", "создателям"), ("by_week", "неделям")):
        lo, hi = pair[key]["interval"]
        yield f"  95% интервал разницы при повторной выборке по {label} от {100 * lo:+.3f} до {100 * hi:+.3f} п.п."
    yield "В каждом сценарии фиксированы те же кандидаты и расходы. Оценка по данным разработки."
