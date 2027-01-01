"""Age-15 net P/L diagnostics. Both the original V3 policy and its clocks are preserved."""

from __future__ import annotations

import gc

from ton_v2 import journal, market, release
from tonml.core import read, require

from . import anchor_view, bounded_view, cash_data, portable, support_view

ROLL = "3aa3c24e2597be6fd07f918a4d06924ecafe4cea4f952127a785789e86c9bd76"
LATE = "05bb7dcdc7b852038d8b089daedf55dc1b2e0a9a25df6388db20c2a34b49f591"


def extend(bundle, row, target):
    panel = row["v3_plus"]
    if not panel["by_nanoton"]:
        return None
    data = {}
    for k, item in panel["by_nanoton"].items():
        if item is None:
            data[k] = None
        else:
            p = [row["profiles"][k]["events"][e] for e in release.core.EVENTS]
            data[k] = [p, item["p_stressed_loss20"], item["p_stressed_positive"]]
    return cash_data.predict(
        bundle, row["t0"], panel["diagnostics"]["fee_bps"], data, target
    )


class Predictor(portable.Predictor):
    def __init__(self, *, preload=True, target=2000):
        super().__init__(preload=preload)
        self.payout = cash_data.load()
        self.support = support_view.precompute(self.payout)
        self.depth = anchor_view.load()
        self.bounded_ns = bounded_view.load()
        self.target = target

    def _finish(self, rows, views, source):
        row = super()._finish(rows, views, source)
        row["cash15"] = extend(self.payout, row, self.target)
        if row["cash15"]:
            support_view.attach(self.payout, self.support, row, views[0]["prefix"])
            anchor_view.attach(self.depth, row, views[0]["prefix"])
            bounded_view.attach(self.depth, self.bounded_ns, row)
        return row

    def _closed(self, record):
        item = super()._closed(record)
        item["cash15"] = None
        return item


class Session(portable.Session):
    def __init__(self, target=2000):
        self._model = Predictor(target=target)
        gc.collect()

    def __call__(self, readings):
        row = portable.timeout(journal.timed(self._model, readings))
        if row["over_budget"]:
            row["cash15"] = None
        return row


def report():
    cash_data.model()
    rolling = read(cash_data.OUT / "rolling_report.json", ROLL)
    late = read(cash_data.OUT / "late_report.json", LATE)
    for result, n in ((rolling, 7735), (late, 502)):
        require(
            result["fit"] == cash_data.PIN
            and not result["execution_allowed"]
            and not result["promotion"]
            and result["statistics"]["all"]["n"] == n,
            "Cash audit",
        )
    return {
        "rolling": rolling,
        "late": late,
        "support": support_view.report(),
        "depth": anchor_view.report(),
        "bounded": bounded_view.report(),
        "execution_allowed": False,
        "promotion": False,
    }


def overview(report):
    yield "Распределение чистого результата по первым 15 секундам · ниже ошибка — лучше."
    yield "Период           Запуски      CRPS частот    CRPS модели      MSE V3   MSE среднего"
    for label, slot in (
        ("154 среза", report["rolling"]),
        ("Поздний архив", report["late"]),
    ):
        s = slot["statistics"]["all"]
        crps = s["comparisons"]["vs_fee_crps"]
        mse = s["comparisons"]["vs_v3_mean"]
        yield f"{label:15} {s['n']:7}     {crps['baseline']:12.6f}    {crps['model']:11.6f}    {mse['baseline']:.6f}      {mse['model']:.6f}"
    yield "CRPS сравнивает распределение с исторической частотой при той же сумме и комиссии. MSE сравнивает средний прогноз с расчётом V3."
    for slot in ("rolling", "late"):
        s = report[slot]["statistics"]["all"]
        crps = s["comparisons"]["vs_balanced_v3_crps"]
        mse = s["comparisons"]["vs_v3_mean"]
        yield f"На {s['n']} запусках замена вероятности плюса V3 на V3+ изменила CRPS на {-crps['reduction_pct']:+.3f}%. Изменение MSE относительно V3 составило {-mse['reduction_pct']:+.2f}%."
    yield "В позднем архиве все три положительные оценки среднего обернулись расчётным минусом. Режим не меняет правила отбора."
    yield "Поправка по глубине резерва сохраняет среднее cash15 и вероятности шести групп выплат."
    for slot, label in (
        ("rolling", "154 среза"),
        ("late", "Поздний архив"),
        ("corrected", "Уточнённые выплаты"),
    ):
        result = report["depth"][slot]["all"]
        base, fit = (
            result["arms"]["base"]["point"],
            result["arms"]["depth_mean"]["point"],
        )
        change = fit["crps"] / base["crps"] - 1
        yield f"{label} · CRPS {base['crps']:.6f} → {fit['crps']:.6f} ({change:+.2%}) · покрытие q10–q90 {base['cover']:.2%} → {fit['cover']:.2%}"
    yield "Уточнение меняет часть выплат в том же позднем архиве. Прогнозы оставлены прежними."
    yield from bounded_view.overview(report["bounded"])
    yield from support_view.overview(report["support"])


def describe(rows):
    for row in rows:
        meta = row.get("cash15")
        key = (row.get("token_sha256") or "вход")[:12]
        if not meta:
            yield f"{key} · нет оценки · {row['v3_plus']['policy']['reason']}"
            continue
        target = meta["net_target_bps"] / 100
        yield f"{key} · сбор {meta['fee_bps'] / 100:g}% · цель ≥{target:+g}% после расходов"
        warning = (row["v3_plus"].get("diagnostics") or {}).get("coverage_warning")
        if warning:
            from .cli import WARN

            yield "Предупреждение. " + WARN[warning]
        depth = any(q and q.get("depth") for q in meta["by_nanoton"].values())
        if depth:
            yield "P(цель) и квантили учитывают глубину резерва. Среднее и вероятности плюса, убытка от 20% и достижения +20% сохранены."
        else:
            yield "Глубина резерва недоступна. Показано исходное распределение cash15."
        yield "  TON   P(цель)   P(плюс)   P(≤−20%)   Нет входа   Списание   Среднее     q10     q50     q90"
        for k in market.KEYS:
            item = meta["by_nanoton"][k]
            if item is None:
                yield f"{int(k) / 1e9:5g} · сумма недоступна"
                continue
            law = item.get("depth") or item
            q = [v / int(k) for v in law["quantiles_nanoton"]]
            probability = f"{law['p_reach_net']:.2%}" if item["training_hits"] else "—"
            yield f"{int(k) / 1e9:5g}   {probability:>7}   {item['p_positive']:7.2%}    {item['p_loss20']:7.2%}     {item['p_ordinary_miss']:7.2%}    {item['p_writeoff']:7.2%}   {item['mean_capped_roi']:+7.2%}   {q[0]:+6.1%}  {q[1]:+6.1%}  {q[2]:+6.1%}"
        yield from bounded_view.describe(meta)
        yield from support_view.describe(meta)
        hits = [q for q in meta["by_nanoton"].values() if q]
        if hits and any(q["training_hits"] and not q["same_fee_hits"] for q in hits):
            yield "Для суммы с нулём примеров при этой комиссии оценка опирается на другие комиссии. Перенос не подтверждён."
        if hits and any(q["same_fee_hits"] < 10 for q in hits):
            yield (
                "Мало совпадений при этой комиссии. Число примеров достижения цели для доступных сумм по порядку · "
                + ", ".join(str(q["same_fee_hits"]) for q in hits)
                + "."
            )
    yield "Обычная симуляция · вход +20 с, выход +80 с. Предел роста +100%. Суммы оцениваются по отдельности."
    yield "Списание означает неопределённую выплату. Оно включено в потери от 20%. Отказ стоит 0,000388735 TON."
    yield "q10, q50 и q90 делят прогноз выплат по уровням 10%, 50% и 90%. Прочерк означает, что в обучении цель не встречалась. Она остаётся возможной."
    yield "Оценка среднего на поздних запусках уступила V3. Этот расчёт не используется для отбора."


def run(args, output):
    if args.report:
        q = report()
        output(q, overview(q), args.json)
        return
    target = 2000 if args.target_pct is None else args.target_pct
    if args.files:
        rows = [Session(target)(args.files)]
        lines = ["Расчёт по файлам. Полнота и время доставки данных не подтверждены."]
    else:
        rows = Predictor(preload=False, target=target).demo()
        lines = ["Исторические примеры. Веса выпущены позже запуска."]
    lines.extend(describe(rows))
    output(
        {
            "rows": rows,
            "net_target_bps": target,
            "fit": cash_data.PIN,
            "archived_example": not args.files,
            "execution_allowed": False,
        },
        lines,
        args.json,
    )
