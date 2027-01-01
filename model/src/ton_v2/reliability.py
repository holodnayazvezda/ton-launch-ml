"""Descriptive reliability on frozen daily predictions. No fitting, search or holdout data."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from statistics import fmean

from tonml.core import iso, require

from . import history, release, segments, sizing
from . import kernel as k
from . import market as m

RISK_EDGES = (0.05, 0.10, 0.20, 0.40, 0.60)
# A strict positive mean is the decision boundary. Zero belongs to the skipped group.
ROI_EDGES = (-0.20, -0.10, -0.05, 0.00, 0.05, 0.10)


def group(rows, edges, *, positive_side=False):
    """Each row is one launch, including only the selected amount or a single fixed size."""
    groups = [[] for _ in range(len(edges) + 1)]
    for pred, target, owner, positive in rows:
        ordinal = bisect_right(edges, pred)
        if positive_side and pred == 0.0 and 0.0 in edges:
            ordinal -= 1
        groups[ordinal].append((pred, target, owner, positive))
    cells = []
    for i, values in enumerate(groups):
        if not values:
            continue
        pred, target, owners, positive = zip(*values, strict=True)
        cases = Counter(owners)
        cells.append(
            {
                "bin": i,
                "n": len(values),
                "issuers": len(cases),
                "largest_owner": max(cases.values()),
                "estimated": fmean(pred),
                "realized": fmean(target),
                "positive": sum(positive),
                "gap": fmean(target) - fmean(pred),
            }
        )
    require(sum(c["n"] for c in cells) == len(rows), "Lost observations")
    return {
        "edges": list(edges),
        "n": len(rows),
        "bins": cells,
        "weighted_abs_gap": sum(abs(c["gap"]) * c["n"] for c in cells) / len(rows)
        if rows
        else None,
    }


def forecasts():
    folds = history.payload("folds")
    for sample in history.payload("inputs"):
        out = history.forward(sample, folds[str(sample["cut"])])
        scores = out["profiles"]
        valid = [p for p in scores.values() if p["coherent"]]
        pick = max(
            valid,
            key=lambda p: (p["expected_capped_roi"], -p["stake_nanoton"]),
            default=None,
        )
        eligible = out["seen"] >= 500
        watch = eligible and pick is not None and pick["expected_capped_roi"] > 0
        require(watch == (out["decision"]["state"] == "watch"), "Unexpected decision")
        yield (
            out["token"],
            out["issuer"],
            out["t0"],
            {
                a: (
                    p["p_stressed_loss20"],
                    p["table_risk"],
                    p["expected_capped_roi"],
                    p["roi_components"]["posterior"],
                )
                for a, p in scores.items()
            },
            (str(pick["stake_nanoton"]), pick["expected_capped_roi"])
            if eligible and pick
            else None,
            segments.segment(sample),
        )


def report():
    rows = list(forecasts())
    truth = dict(history.payload("outcomes"))
    require(
        len(rows) == len({r[0] for r in rows}) == len(truth) == 7735,
        "Different population",
    )
    risk = {a: [] for a in m.KEYS}
    roi = []
    december = []
    for token, owner, stamp, probs, choice, _segment in rows:
        labels = truth[token]
        require(set(labels) == set(probs), "Wrong scope")
        for a, (p, *_) in probs.items():
            _, pay, status = labels[a]
            require(
                0 < p < 1 and status in (0, 1, 2) and pay >= -int(a) - k.e.COST,
                "Out of range",
            )
            risk[a].append((p, int(5 * pay <= -int(a)), owner, int(pay > 0)))
        if choice:
            a, score = choice
            _, pay, _ = labels[a]
            row = (score, min(1.0, pay / int(a)), owner, int(pay > 0))
            roi.append(row)
            if iso(stamp)[:7] == "2026-12":
                december.append(row)

    def scored(inputs):
        out = group(inputs, ROI_EDGES, positive_side=True)
        chosen = [r for r in inputs if r[0] > 0]
        out["watch"] = group(chosen, ())["bins"]
        return out

    require(
        sum(map(len, risk.values())) == 30937
        and len(roi) == 7072
        and len(december) == 1024,
        "Historical counts",
    )
    return {
        "model": release.BUNDLE,
        "execution_allowed": False,
        "source": "development_walk_forward",
        "intervals": "Lower inclusive and upper exclusive except ROI=0 belongs with skipped launches.",
        "loss20_by_nanoton": {a: group(r, RISK_EDGES) for a, r in risk.items()},
        "segments": segments.audit(rows, truth),
        "sizing": sizing.compare(rows, truth),
        "best_roi": scored(roi),
        "december_best_roi": scored(december),
    }


def human(doc):
    yield "Оценка вероятности потери от 20% по историческим срезам"
    yield "Каждая сумма рассматривается отдельно. Столбцы риска показывают средние внутри интервала."
    yield "   TON   Интервал        Число     Прогноз     Частота   Создатели"
    for a, series in doc["loss20_by_nanoton"].items():
        bounds = (0.0, *RISK_EDGES, 1.0)
        for cell in series["bins"]:
            i = cell["bin"]
            interval = f"{bounds[i]:.0%}…{bounds[i + 1]:.0%}"
            yield f"{int(a) / 1e9:6g}   {interval:<12}{cell['n']:9d}{cell['estimated']:12.2%}{cell['realized']:12.2%}{cell['issuers']:12d}"
    yield "Одна лучшая допустимая сумма на запуск после начального периода"
    yield "   Оценка ROI          Число    Прогноз      Итог     В плюсе    Создатели"
    labels = (
        "ниже −20%",
        "−20% … −10%",
        "−10% … −5%",
        "−5% … 0%",
        "выше 0% до 5%",
        "5% … 10%",
        "от 10%",
    )

    def line(name, cell):
        return f"   {name:<17}{cell['n']:8d}{cell['estimated']:+11.2%}{cell['realized']:+11.2%}{cell['positive']:11d}{cell['issuers']:12d}"

    for cell in doc["best_roi"]["bins"]:
        yield line(labels[cell["bin"]], cell)
    yield line("Все отмеченные", doc["best_roi"]["watch"][0])
    yield line("Из них в декабре", doc["december_best_roi"]["watch"][0])
    yield "Итог по ROI ограничен сверху на +100% для каждого запуска. Лимиты портфеля не применялись."
    yield "Соседние запуски одного создателя связаны. Малые группы дают нестабильные средние."
    yield from segments.human(doc["segments"])
    yield from sizing.human(doc["sizing"])
