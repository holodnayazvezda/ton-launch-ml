"""Human-readable terminal output for a small, offline TON model."""

from __future__ import annotations

from tonml.core import TON, iso

from . import kernel as k
from . import market as m


def explain_roi(best):
    c = best["roi_components"]
    yield f"  Как получилась оценка для {best['stake_nanoton'] / TON:g} TON, в процентных пунктах"
    for key, name in (
        ("posterior", "Среднее по семи исходам"),
        ("curve", "Кривая цены, сумма и константа"),
        ("event_odds", "Вероятности исходов"),
        ("flow", "Потоки покупок и продаж"),
        ("timing", "Время и концентрация"),
        ("history", "Прошлые запуски участников"),
        ("clipping", "Ограничение диапазона"),
    ):
        yield f"    {name:<35} {100 * c[key]:+8.3f}"
    yield f"    {'Итог':<35} {100 * best['expected_capped_roi']:+8.3f}"
    yield f"    При отсутствии новых сделок расчёт по кривой даёт {best['flat_path_roi']:+.2%}."
    yield "    Вклады показывают формулу модели. Причинную связь по ним установить нельзя."


def human(row, explain=False):
    if "line" in row:
        yield f"Задание {row['line']}   {row.get('id') or '—'}"
    if row.get("status") == "invalid":
        yield "  Вход отклонён. " + row.get("error", "Проверьте файлы.")
        return
    label = row["token_sha256"][:12]
    v = row["v2"]
    tag = (
        "после фиксации весов" if v["weights_precede_launch"] else "исторический повтор"
    )
    yield f"{iso(row['t0'])}   {label}   {tag}   чтений {row['observations']}"
    if row["status"] == "conflict":
        yield "  НЕТ РЕШЕНИЯ   Чтения расходятся. Все суммы заблокированы."
        return
    yield f"  Транзакций {row['transactions']}   Сделок {row['trades']}   Сторонних покупателей с заявкой {row['first_buyers']}"
    if row["trades"] == 0:
        yield "  За первые 15 секунд нет сделок. Прогноз не содержит наблюдаемой динамики покупок."
    yield "    TON    рост ≥20%    с задержкой    без входа    риск ≥20%    оценка ROI"
    for key in m.KEYS:
        prefix = f"  {int(key) / TON:5.1f}"
        base = row["profiles"][key]
        p = v["by_nanoton"][key]
        if p is None:
            yield prefix + (
                "    заблокировано"
                if base["status"] == "blocked"
                else "    нет котировки"
            )
            continue
        yield (
            prefix + f"{base['p_up20']:12.2%}{base['p_up20_delay_5_10']:15.2%}"
            f"{base['events'][k.base.EVENTS[0]]:13.2%}{p['p_stressed_loss20']:13.2%}"
            f"{p['expected_capped_roi']:+14.2%}"
            + ("" if p["coherent"] else "   оценки несовместимы")
        )
    pick = v["policy"]
    if pick["state"] == "watch":
        yield f"  НАБЛЮДАТЬ   Максимальная оценка ROI выше нуля для {pick['stake_nanoton'] / TON:g} TON."
    elif pick["state"] == "skip":
        yield "  ПРОПУСК   Среди доступных сумм нет положительной оценки ROI."
    elif pick["reason"] == "local_timeout":
        yield "  НЕТ РЕШЕНИЯ   Превышен бюджет расчёта."
    else:
        yield "  НЕТ РЕШЕНИЯ   Нет согласованных доступных сумм."
    if explain:
        usable = [p for p in v["by_nanoton"].values() if p and p["coherent"]]
        if usable:
            best = max(
                usable, key=lambda p: (p["expected_capped_roi"], -p["stake_nanoton"])
            )
            yield from explain_roi(best)
    if "local_inference_ns" in row:
        yield f"  Локальный расчёт {row['local_inference_ns'] / 1e6:.3f} мс" + (
            "   БЮДЖЕТ ПРЕВЫШЕН" if row["over_budget"] else ""
        )


def legend():
    yield "Рост и отказ рассчитаны по исходному условному сценарию."
    yield "Риск и ROI используют нижнюю оценку результата с дополнительными расходами."
    yield "Доходность для среднего ограничена сверху на +100%. Прогнозы не складываются."
    yield "Только наблюдение. Ордера и доступ к кошельку отключены."


def timeline(card, *, all_rows):
    records = card["ledger"]
    yield "Повтор по времени • варианты, отобранные до появления исхода"
    yield "Один активный токен. Повтор создателя в те же сутки запрещён."
    yield "  UTC начала           сумма      прогноз        итог      баланс     статус"
    shown = records if all_rows else card["examples"]
    names = {"refused": "нет входа", "known": "расчёт", "unknown": "неясный выход"}
    for r in shown:
        yield (
            f"  {iso(r['t0'])[:19]}  {r['stake'] / TON:5g}    {r['score']:+8.2%}    "
            f"{r['pnl'] / TON:+8.3f}   {r['after'] / TON:8.3f}     {names[r['outcome']]}"
        )
    if not all_rows:
        yield "  Показаны первые случаи каждого типа. Баланс учитывает промежуточные попытки."
    summary = card["cash_paper"]
    yield f"Попыток {summary['attempts']}, в плюсе {summary['positive']}. Старт 10 TON, остаток {summary['ending_nt'] / TON:.3f} TON."
    yield f"Максимальная просадка {summary['drawdown_nt'] / TON:.3f} TON. Остановка {summary['last']}."
    yield "При неизвестном исходе списаны сумма и расходы. Дальнейшие попытки отменены."
    yield "Историческая симуляция с весами каждого периода. Результат не подтверждает прибыль в реальном времени."


def overview(card):
    v = card["development"]
    yield "Модель TON V2  •  проверка по времени"
    yield f"Обучение расширенного риска охватило {v['train']} активных запусков."
    yield f"В сравнении {v['folds']} среза, {v['active']} активных токенов и {v['profiles']} сценариев."
    yield "                             ориентир      V2"
    yield f"  Brier убытка ≥20%          {v['risk_base']:.6f}    {v['risk']:.6f}"
    yield f"  MSE ограниченного ROI      {v['roi_base']:.6f}    {v['roi']:.6f}"
    yield f"  AP роста ≥20%              {v['ap']:.6f}    {v['ap']:.6f}"
    yield f"После начального периода в отбор попало {v['offers']} из {v['eligible']} запусков."
    yield f"Положительный итог после расходов у {v['positive']}. Номинальный рост ≥20% у {v['nominal']}."
    yield "Это оценки по прошлым срезам. Для реальных заявок модель не проверена."
    yield "Более поздние окна проверены отдельно. Для Brier и MSE меньше означает лучше."
    for label, group in sorted(
        card["audit"].items(), key=lambda pair: pair[1]["start"]
    ):
        a = group["metrics"]
        yield f"  {label}   {group['start']} … {group['last']}"
        yield f"  Запусков {group['launches']}, отмечено {group['nominated']}, в плюсе из них {group['positive_nominations']}."
        yield f"  Токенов с ростом ≥20% хотя бы при одной сумме {group['counts'].get('nominal_tokens', 0)}."
        yield f"  В плюсе хотя бы при одной сумме {group['counts'].get('positive_tokens', 0)}."
        if a:
            yield f"  Риск в среднем {a['mean_risk']:.2%}, частота {a['stress20']:.2%}. Brier {a['brier_base']:.5f} → {a['brier']:.5f}."
            yield f"  MSE оценки ROI {a['mse_base']:.5f} → {a['mse']:.5f}."
    yield "Ориентир Brier и MSE — таблицы средних для семи исходов. AP роста сохранена."
    yield "Измерения выполнены на архиве. Своевременность и реальное исполнение не подтверждены."
