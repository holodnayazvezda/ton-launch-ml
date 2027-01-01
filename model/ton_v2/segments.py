"""Subgroup diagnostics for the frozen selection policy and matured, historical predictions."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from tonml.core import iso, require

from . import market as m

LABELS = {
    "new_idle": "Без истории, нет сделок",
    "new_traded": "Без истории, есть сделки",
    "known_idle": "С историей, нет сделок",
    "known_traded": "С историей, есть сделки",
}


def label(known, traded):
    return ("known_" if known else "new_") + ("traded" if traded else "idle")


def segment(sample):
    shared = sample["parts"][1]
    fields = (*m.fm.FLOW, *m.TIMING, *m.COHORT)
    require(len(shared) == len(fields), "Wrong shared vector")
    known = shared[fields.index("creator_known")]
    trades = shared[fields.index("tick_count")]
    require(known in (0.0, 1.0) and 0.0 <= trades < 1.0, "Wrong subgroup features")
    return label(known == 1, trades > 0)


def row(owner, choice, probs, labels):
    """Each token contributes once. Error metrics cover all available amounts."""
    errors = []
    for a, (risk, guide, expected, reference) in probs.items():
        _, pay, _ = labels[a]
        loss = 5 * pay <= -int(a)
        target = min(pay / int(a), 1.0)
        errors.append(
            (
                (risk - loss) ** 2,
                (guide - loss) ** 2,
                (expected - target) ** 2,
                (reference - target) ** 2,
            )
        )
    brier, base, mse, control = map(fmean, zip(*errors, strict=True))
    available = choice is not None
    watch = available and choice[1] > 0
    won = watch and labels[choice[0]][1] > 0
    event = any(y >= 5 for y, _, _ in labels.values())
    return {
        "issuer": owner,
        "eligible": available,
        "watch": watch,
        "won": won,
        "any_nominal": event and available,
        "hit": watch and labels[choice[0]][0] >= 5,
        "known_positive": available and any(pay > 0 for _, pay, _ in labels.values()),
        "brier": brier,
        "brier_base": base,
        "mse": mse,
        "mse_base": control,
    }


def aggregate(rows):
    require(rows, "Empty subgroup")
    totals = {
        k: sum(int(r[k]) for r in rows)
        for k in ("eligible", "watch", "won", "any_nominal", "hit", "known_positive")
    }
    return {
        "n": len(rows),
        "issuers": len({r["issuer"] for r in rows}),
        "selected_issuers": len({r["issuer"] for r in rows if r["watch"]}),
        **totals,
        **{
            k: fmean(r[k] for r in rows)
            for k in ("brier", "brier_base", "mse", "mse_base")
        },
    }


def audit(rows, truth):
    groups = defaultdict(list)
    for token, owner, stamp, probs, choice, name in rows:
        require(name in LABELS, "Unknown subgroup")
        point = row(owner, choice, probs, truth[token])
        keys = (name, name.split("_")[0], name.split("_")[1], "all")
        for key in keys:
            groups[key].append(point)
            if iso(stamp)[:7] == "2026-12":
                groups["december_" + key].append(point)
    result = {n: aggregate(group) for n, group in groups.items()}
    require(sum(result[k]["n"] for k in LABELS) == len(rows), "Dropped segment")
    return result


def human(data):
    yield "История создателя и сделки за 15 секунд"
    yield "                                 Всего   Допуск  Отбор  В плюсе    Brier до → после"
    for name, title in LABELS.items():
        v = data[name]
        yield f"   {title:<28}{v['n']:7d}{v['eligible']:8d}{v['watch']:7d}{v['won']:9d}    {v['brier_base']:.4f} → {v['brier']:.4f}"
    yield "История означает наличие завершённого запуска создателя в данных на дату среза."
    yield "Для Brier учитываются все доступные суммы с общим весом один на запуск, в том числе до начала отбора."
