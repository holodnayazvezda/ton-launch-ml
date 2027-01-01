"""One recorded launch. Rebuild both clocks before opening any payout evidence."""

from __future__ import annotations

import math
import sys

import ton_final_core as core
from ton_v3 import cli as original
from tonml.core import digest, iso, read, require

from . import arrivals_view, cash_view, demand_view, partition, payoff_view, route_view
from .exhibit_source import ITEMS, OUT, SLOT


def _match(a, b):
    if type(a) is float and type(b) is float:
        require(math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12), "Forecast changed")
    elif type(b) is dict:
        require(type(a) is dict and a.keys() == b.keys(), "Forecast schema changed")
        for k in b:
            _match(a[k], b[k])
    elif type(b) is list:
        require(type(a) is list and len(a) == len(b), "Forecast list changed")
        for x, y in zip(a, b, strict=True):
            _match(x, y)
    else:
        require(type(a) is type(b) and a == b, "Forecast metadata changed")


def first_forecast(view, *, explain=False):
    early = cash_view.Predictor(preload=False)
    row = early._finish([core._score(early._model, view)], [view], "archived_example")
    if explain:
        from .exhibit_trace import components

        row["positive_breakdown"] = components(early, view, row)
    return row


def _evaluate(inputs, *, explain=False):
    token = first_forecast(inputs["first"], explain=explain)
    late = inputs["second"]
    row = route_view.evaluate(
        payoff_view.load(),
        demand_view.params(),
        arrivals_view.load(),
        route_view.load(),
        late["launch"],
        late["events"],
    )
    return token, row


def _confirm(doc):
    t = doc["t0"]
    for key, age in (("first", 15), ("second", 80)):
        stream = doc["receipts"][key]
        require(len(stream) == 3, "Three observations expected")
        prior = (t + age) * 10**9
        for i, z in enumerate(stream):
            require(
                prior
                <= z["asked"]
                <= z["received"]
                <= z["published"]
                < (t + age + 5) * 10**9
                and z["asked"] >= (t + age + 2 * i) * 10**9
                and z["sequence"] == ITEMS[key][1] + i - 1
                and z["original_page"] == doc["pages"][key]
                and 0 < z["inference_ns"] <= 40_000_000
                and z["time_from_activation"] == (z["published"] - t * 10**9) / 1.0e9,
                "Invalid timeline",
            )
            prior = z["published"]
    return {k: x[1]["time_from_activation"] for k, x in doc["receipts"].items()}


def compute(doc, *, explain=False):
    # The model accepts exactly the already verified prefixes. Recorded
    # forecasts, durations and later outcomes are used only after scoring.
    a, b = _evaluate(doc["inputs"], explain=explain)
    v = a["v3_plus"]
    cash = a["cash15"]
    require(
        doc["t0"] == a["t0"] == b["activation_utc"]
        and doc["token_sha256"] == a["token_sha256"] == b["token_sha256"]
        and v["policy"] == a["v3"]["policy"]
        and not b["reason"]
        and v["weights_precede_launch"]
        and b["training_and_rule_before_launch"]
        and not (
            doc["execution_allowed"] or a["execution_allowed"] or b["execution_allowed"]
        ),
        "Stamps",
    )
    _match(
        {"policy": v["policy"], "profile": v["by_nanoton"], "weights": v["sha256"]},
        doc["recorded"]["first"],
    )
    _match({k: b[k] for k in doc["recorded"]["second"]}, doc["recorded"]["second"])
    confirmed = _confirm(doc)
    data = {
        "token_sha256": doc["token_sha256"],
        "activation_utc": doc["t0"],
        "date": iso(doc["t0"]),
        "fee_bps": b["fee_bps"],
        "first_clock": [15, 20, 80],
        "second_clock": [80, 85, 245],
        "confirmed_after_activation_s": confirmed,
        "readings": doc["receipts"],
        "policy_source": "v3",
        "policy": v["policy"],
        "original_forecasts_reproduced": True,
        "forecast_times_verified_on_chain": False,
        "delivery_proves_completeness": False,
        "fresh_timestamp": False,
        "network_requests": 0,
        "trading_signal": False,
        "execution_allowed": False,
        "replay_diagnostics": {
            "demand": b["demand"],
            "route": b["route"],
            "depth_precedes_launch": cash["depth_precedes_launch"],
            "bounded_precedes_launch": cash["bounded_precedes_launch"],
            "cash_precedes_launch": cash["weights_precede_launch"],
            "payoff_precedes_launch": b["combination_precedes_launch"],
        },
        "by_nanoton": {},
    }
    for size in partition.SIZES:
        key = str(size)
        early = v["by_nanoton"][key]
        c = cash["by_nanoton"][key]
        late = b["by_nanoton"][key]
        data["by_nanoton"][key] = {
            "first": {
                "p_positive": early["p_stressed_positive"],
                "p_loss20": early["p_stressed_loss20"],
                "p_nominal_miss": early["p_nominal_miss"],
                "mean_v3": early["expected_capped_roi"],
                "p_nominal20": early["p_nominal_up20"],
                "marginals_consistent": early["marginals_consistent"],
            },
            "second": {
                "p_positive": late["positive"],
                "p_loss20": late["loss20"],
                "p_miss": late["miss"],
                "p_writeoff": late["unresolved"],
                "p_nominal20": late["nominal20"],
            },
            "replay": {
                "first_depth": c["depth"],
                "first_p_net20": c["p_net20"],
                "first_mean_cash15": c["mean_capped_roi"],
                "second_mean": b["payoff"][key]["mean"],
                "second_p_positive_via_reserve": b["route"]["by_nanoton"][key],
            },
        }
    if explain:
        data["positive_breakdown"] = a["positive_breakdown"]
    return data


def run(*, raw=False, explain=False):
    from .exhibit_pin import INPUT, OBSERVED

    doc = read(OUT / "input.json", INPUT)
    require(
        set(doc["pages"]) == set(ITEMS)
        and all(digest(OUT / (k + ".bin")) == h for k, h in doc["pages"].items()),
        "Public inputs",
    )
    if raw:
        from .exhibit_source import verify_inputs

        verify_inputs(INPUT)
    result = compute(doc, explain=explain)
    # The outcome file is opened only after the two model calls and comparisons.
    outcome = read(OUT / "observed.json", OBSERVED)
    require(
        outcome["input"] == INPUT
        and outcome["token_sha256"] == result["token_sha256"]
        and outcome["t0"] == doc["t0"]
        and outcome["calendar"] == SLOT
        and not outcome["execution_allowed"]
        and outcome["real_orders"] == 0
        and set(outcome["by_nanoton"]) == set(result["by_nanoton"]),
        "Payout cohort",
    )
    result["simulation"] = outcome
    return result


def describe(q):
    p = q["policy"]
    a = q["confirmed_after_activation_s"]
    yield f"Один запуск Uranus 3.1 · {q['date']} · токен {q['token_sha256'][:12]} · сбор {q['fee_bps'] / 100:g}%"
    yield f"По часам UTC две совпавшие записи получены к +{a['first']:.3f} с и +{a['second']:.3f} с. Исходные прогнозы пересчитаны и совпали."
    yield f"Решение V3 · {original.LABELS[p['state']]} ({p['state']}) · {original.WHY[p['reason']]}. Ордеров нет."
    yield "Для каждой суммы показаны два отдельных сценария входа. Итоги после расходов не суммируются."
    yield "                     +15 → 20 → 80 с               +80 → 85 → 245 с"
    yield "Сумма TON     P(плюс)    P(≤−20%)    Итог TON     P(плюс)    P(≤−20%)    Итог TON"
    for size in partition.SIZES:
        key = str(size)
        r = q["by_nanoton"][key]
        start, end = r["first"], r["second"]
        y = q["simulation"]["by_nanoton"][key]

        def amount(k, observed=y):
            if observed[k + "_status"] == "unknown":
                return "списание"
            return f"{observed[k] / 1e9:+.5f}"

        proba = f"{start['p_positive']:.2%}" if start["marginals_consistent"] else "—"
        yield f"{size / 1e9:9g}     {proba:>7}     {start['p_loss20']:7.2%}    {amount('first'):>9}     {end['p_positive']:7.2%}      {end['p_loss20']:7.2%}    {amount('second'):>9}"
    if any(
        not item["first"]["marginals_consistent"] for item in q["by_nanoton"].values()
    ):
        yield "Прочерк скрывает оценку плюса, которая противоречит другим вероятностям. Согласованные оценки покажет --joint."
    x = q["by_nanoton"]["1000000000"]
    ext = q["replay_diagnostics"]
    demand = ext["demand"]["blended_probability"]
    via = ext["route"]["p_sufficient_1ton"]
    yield f"На +15 с прогноз доходности V3 для 1 TON при ограничении прибыли до +100% равен {x['first']['mean_v3']:+.2%}."
    if "positive_breakdown" in q:
        from .exhibit_trace import describe as explain_components

        yield from explain_components(q["positive_breakdown"])
    yield "Дополнительный пересчёт при подготовке сборки. Эти значения не входили в исходный журнал."
    if "positive_breakdown" in q:
        d = ext["demand"]
        yield f"Для прогноза покупки другим адресом на +80 с усредняем оценки регрессии {d['probability']:.2%} и процесса Хоукса {d['process_probability']:.2%}."
    yield f"На +80 с · покупка другим адресом {demand:.2%} · достаточный приток {via:.2%} · шанс плюса через приток {x['replay']['second_p_positive_via_reserve']:.2%}."
    yield f"В [85, 245) другие адреса совершили {q['simulation']['external_buys']} покупок. Одного примера мало для оценки качества."
    yield "На позднем архиве для 1 TON первый прогноз плюса уступил оценке по ставке и комиссии."
    yield "Для сравнения с частотой на обучении используйте --report --explain. По новым запускам смотрите --field --explain."
    yield "Цифры симуляции не являются реальными выплатами."


if __name__ == "__main__":
    from .cli import no_network

    sys.addaudithook(no_network)
    data = run(raw=True)
    print("verified", data["token_sha256"][:12])
