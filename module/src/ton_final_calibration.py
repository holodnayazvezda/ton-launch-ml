"""Reliability of historical out-of-fold predictions, without refitting the model."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from statistics import fmean

import ton_final_history as history
from tonml.core import iso, require

# Fixed probability bins, never selected according to observed labels.
BINS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80)
NAMES = ("gain", "robust", "severe")


def reliability(rows):
    """Each tuple is a single (probability, outcome, issuer) from a distinct launch."""
    if not rows:
        return None
    by_bin = [[] for _ in range(1 + len(BINS))]
    for p, y, issuer in rows:
        require(math.isfinite(p) and 0 <= p <= 1 and y in (0, 1), "Invalid forecast")
        by_bin[bisect_right(BINS, p)].append((p, y, issuer))
    groups = []
    for i, section in enumerate(by_bin):
        if not section:
            continue
        counts = Counter(row[2] for row in section)
        n = len(section)
        hits = sum(y for _, y, _ in section)
        mean = fmean(p for p, _, _ in section)
        groups.append(
            {
                "low": BINS[i - 1] if i else 0.0,
                "high": BINS[i] if i < len(BINS) else 1.0,
                "n": n,
                "hits": hits,
                "forecast": mean,
                "observed": hits / n,
                "issuers": len(counts),
                "largest_issuer": max(counts.values()),
            }
        )
    score = history.binary([(p, y) for p, y, _ in rows])
    n = score["n"]
    return {
        **score,
        "issuers": len({r[2] for r in rows}),
        "forecast": score["expected"] / n,
        "observed": score["hits"] / n,
        "ece": math.fsum(g["n"] * abs(g["observed"] - g["forecast"]) for g in groups)
        / n,
        "bins": groups,
    }


def panel(rows):
    if not rows:
        return None
    measures = {k: [] for k in NAMES}
    for author, cell in rows:
        event, p, odds = cell[:3]
        measures["gain"].append((p, int(event >= 5), author))
        measures["robust"].append((odds[6], int(event == 6), author))
        measures["severe"].append((odds[2], int(event == 2), author))
    return {k: reliability(v) for k, v in measures.items()}


def report(all_rows, start=None, stop=None):
    """One selected amount per launch and four separate fixed-amount reports."""
    rows = [
        r
        for r in all_rows
        if (start is None or start <= r.t0) and (stop is None or r.t0 < stop)
    ]
    require(rows, "Нет прогнозов за выбранный период")
    active = [r for r in rows if any(r.cells)]
    selected = [(r.author, r.cells[r.choice()]) for r in active]
    return {
        "schema": "ton-final-calibration-1",
        "source": "historical_development",
        "tape": history.PIN,
        "first": iso(rows[0].t0),
        "last": iso(rows[-1].t0),
        "calendar": len(rows),
        "active": len(active),
        "excluded": len(rows) - len(active),
        "threshold_applied": False,
        "execution_allowed": False,
        "changed_probabilities": False,
        "amount_selection": "argmax_p_up20_then_smallest_stake",
        "selected": panel(selected),
        "per_size": {
            k: panel([(r.author, r.cells[i]) for r in active if r.cells[i] is not None])
            for i, k in enumerate(history.KEYS)
        },
    }


def human(doc):
    yield f"Проверка вероятностей   {doc['first']} — {doc['last']}"
    yield f"Из {doc['calendar']} запусков у {doc['active']} есть доступная сумма."
    if doc["selected"] is None:
        yield "За выбранный период нет доступных сумм."
        return
    yield "Одна сумма на запуск по наибольшей вероятности роста. Порог отбора не применяется."
    for key, title in zip(
        NAMES, ("Рост ≥20%", "Рост ≥20% при всех задержках", "Убыток ≥20%"), strict=True
    ):
        v = doc["selected"][key]
        yield ""
        yield f"{title}    прогноз {v['forecast']:.2%}    по модели исполнения {v['observed']:.2%}    событий {v['hits']}"
        yield " Диапазон      Запуски     Прогноз     Частота   Создатели   Макс. у одного"
        for b in v["bins"]:
            span = f"{b['low']:.0%}–{b['high']:.0%}"
            yield (
                f" {span:<11}{b['n']:9} {b['forecast']:11.2%} {b['observed']:11.2%}"
                f"{b['issuers']:12}{b['largest_issuer']:17}"
            )
    yield ""
    yield "Расчёт по истории разработки. Запуски одного создателя могут зависеть друг от друга."
    yield "Веса и прогнозы не изменены. Для отдельных сумм добавьте --json."
