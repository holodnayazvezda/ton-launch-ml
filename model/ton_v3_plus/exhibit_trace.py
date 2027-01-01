"""Decompose the pinned demo forecast using just its first 15 seconds."""

from __future__ import annotations

import math

from ton_v2 import kernel, market
from ton_v3 import combine
from tonml.core import require

from . import portable, visible


def components(model, view, row):
    rule = model.plan["methods"]["positive"]
    beta = rule["weight"]
    ids = ("genesis", "returns")
    require(
        model.cfg["enabled"] == ["positive"]
        and not model.cfg["policy_change"]
        and set(model.trees) == set(ids)
        and sorted(rule["members"]) == list(ids)
        and beta == 0.75
        and kernel.decision(row["v3"]["by_nanoton"]) == row["v3_plus"]["policy"],
        "Unexpected demo rule",
    )
    panel = row["v3_plus"]
    predictions, notes = model.geometry(view, visible.parties(view["prefix"]))
    require(notes == panel["diagnostics"], "Demo inputs changed")
    terms = {}
    weights = {"v3": 1 - beta, **{k: beta / len(ids) for k in ids}}
    i = portable.LABELS.index("positive")
    for j, key in enumerate(market.KEYS):
        base = portable.tuple_v3(row, key)
        raw = {
            "v3": base[i],
            **{k: predictions[k][i * len(market.KEYS) + j] for k in ids},
        }
        mixed = math.fsum(raw[k] * weights[k] for k in weights)
        result = combine.bound(i, mixed, int(key))
        profile = panel["by_nanoton"][key]
        require(
            all(0 <= p <= 1 for p in raw.values())
            and math.isclose(
                result, profile["p_stressed_positive"], abs_tol=1e-14, rel_tol=0
            )
            and all(
                profile[f] == base[h] for h, f in enumerate(portable.COLUMNS) if h != i
            ),
            "Wrong blend or changed V3 outputs",
        )
        terms[key] = {
            "components": raw,
            "linear_combination": mixed,
            "after_bounds": result,
            "displayable": profile["marginals_consistent"],
            "robust_exceeds_positive": profile["p_robust_up20"] > result,
            "selection_roi": base[0],
            "eligible_for_selection": row["v3"]["by_nanoton"][key]["coherent"],
        }
    valid = [k for k in terms if terms[k]["eligible_for_selection"]]
    require(
        valid and row["v3"]["policy"]["state"] == "skip", "Unexpected demo selection"
    )
    best = max(valid, key=lambda k: (terms[k]["selection_roi"], -int(k)))
    require(terms[best]["selection_roi"] <= 0, "Demo requires skip")
    return {
        "weights": weights,
        "used_in_policy": False,
        "external_buyers": notes["external_buyers"],
        "raised_nanoton": notes["raised_nanoton"],
        "trees": {k: len(model.trees[k]) for k in ids},
        "features": {k: model.cfg["trees"][k]["width"] for k in ids},
        "by_nanoton": terms,
        "best_eligible_for_comparison_nanoton": int(best),
    }


def describe(parts):
    v = parts["by_nanoton"]["1000000000"]
    w = parts["weights"]
    raw = v["components"]
    require(v["displayable"] and not parts["used_in_policy"], "Demo diagnostic only")
    yield f"Как рассчитан прогноз на +15 с для входа на 1 TON · сторонних покупателей {parts['external_buyers']}, собрано {parts['raised_nanoton'] / 1e9:.4f} TON."
    yield f"  V3 · {w['v3']:.0%} × {raw['v3']:.4%}"
    for name in ("genesis", "returns"):
        yield f"  {name} · {w[name]:.1%} × {raw[name]:.4%} · {parts['trees'][name]} деревьев, признаков {parts['features'][name]}"
    yield f"  Сумма вкладов даёт {v['after_bounds']:.4%}. Это вероятность получить положительную выплату после расходов."
    best = parts["best_eligible_for_comparison_nanoton"]
    roi = parts["by_nanoton"][str(best)]["selection_roi"]
    yield f"Даже лучший прогноз доходности V3 среди доступных сумм отрицательный ({roi:+.2%} при {best / 1e9:g} TON). Поэтому модель пропустила токен."
    if parts["by_nanoton"]["100000000"]["robust_exceeds_positive"]:
        yield "При 0,1 TON шанс устойчивого роста оказался выше шанса любого плюса. Отдельные оценки не согласуются."
