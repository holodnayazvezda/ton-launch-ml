"""Optional constant-state calculation. Never feeds into predictions or decisions."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

from research.ton_v3_plus_curve import hurdle
from ton_v2 import market
from tonml.core import digest, encode, read, require

from . import portable, sources

SCENARIOS = sources.HOME / "scenarios.json"
CURVE = "ae4c14ed13650d5f2317adb480f510715f6283e65ffa96695fb2194f8d447fe4"


def sensitivity(px):
    s = hurdle.snapshot(px)
    by_amount = {}
    require(tuple(hurdle.STAKES) == tuple(market.SIZES), "Amount drift")
    for stake in hurdle.STAKES:
        baseline = hurdle.solve(s, stake)
        other = hurdle.solve(s, stake, hurdle.STRESS)
        by_amount[str(stake)] = {
            "status": baseline.status,
            "stress_status": other.status,
            "required_payment_nanoton": baseline.required_payment,
            "required_payment_stress_nanoton": other.required_payment,
            "roundtrip_pnl_nanoton": baseline.flat_net,
        }
    return {
        "by_nanoton": by_amount,
        "fee_bps": s.base_fee_bps,
        "cost_nanoton": hurdle.COST,
        "stress_cost_nanoton": hurdle.STRESS,
        "target_pct": 20,
        "conditions": "Static visible state until entry, one other ordinary buy, then a complete sale. No partner fee or migration. The payment is external, not the model stake.",
        "execution_allowed": False,
        "used_in_policy": False,
    }


def label(v):
    return "—" if v is None else f"{v / 1e9:,.3f}".replace(",", " ")


def show(scene):
    if not scene:
        return
    yield "Какой платёж другого покупателя нужен для +20%, в TON"
    yield "Вложение   Базовые расходы   С доп. расходами   Без покупателя, P/L"
    for k in market.KEYS:
        item = scene["by_nanoton"][k]
        x = (
            "нет порога"
            if item["status"] == "unreachable_single_buy"
            else label(item["required_payment_nanoton"])
        )
        y = (
            "нет порога"
            if item["stress_status"] == "unreachable_single_buy"
            else label(item["required_payment_stress_nanoton"])
        )
        pnl = label(item["roundtrip_pnl_nanoton"])
        yield f"{int(k) / 1e9:>8g} {x:>17} {y:>18} {pnl:>21}"
    yield "Допускаем, что до входа цена не меняется. Между входом и продажей — одна внешняя покупка."
    yield "Учитываем базовую комиссию кривой. Партнёрские сборы и миграция исключены."
    yield "Это один сценарий. Модель оценивает разные варианты движения цены."
    yield "Значения округлены до 0,001 TON. Точные суммы в нанотонах доступны с --json."
    yield "Расходы за вход и выход вместе в двух сценариях составляют 0,006967256 и 0,016967256 TON."
    yield "Последняя колонка показывает результат без внешней покупки с базовыми расходами."
    if any(
        "unreachable_single_buy" in (v["status"], v["stress_status"])
        for v in scene["by_nanoton"].values()
    ):
        yield "«Нет порога» означает, что одной обычной покупкой до миграции цель +20% не достигается."
    if any(v["roundtrip_pnl_nanoton"] is None for v in scene["by_nanoton"].values()):
        yield "Прочерк означает, что для этого сценария расчёт недоступен."


class ExplainPredictor(portable.Predictor):
    def __init__(self, *, preload=True):
        require(digest(hurdle.__file__) == CURVE, "Unpinned curve")
        super().__init__(preload=preload)

    def panel(self, t, view, previous, policy):
        panel = super().panel(t, view, previous, policy)
        if view is not None:
            panel["scenario"] = sensitivity(view["prefix"])
        return panel


class Session(portable.Session):
    def __init__(self):
        self._model = ExplainPredictor()


def load():
    s = Session()
    gc.collect()
    return s


def case(item):
    from .scenario_pin import SNAPSHOT

    report = read(SCENARIOS, SNAPSHOT)
    require(
        report["parent"] == portable.configuration()[3] and report["curve"] == CURVE,
        "Different scenarios",
    )
    return report["items"][item["token_hash"]]


def build():
    cfg, _, _, proof = portable.configuration()
    examples = read(sources.HOME / "examples.json", cfg["examples"])
    keep = {x["token_hash"]: x["fee_bps"] for x in examples}
    items = {}
    require(digest(hurdle.__file__) == CURVE, "Curve changed")
    for k, px in sources.train_prefixes():
        if k not in keep:
            continue
        result = sensitivity(px)
        require(
            k not in items and keep[k] == result["fee_bps"],
            "Inconsistent scenario clock",
        )
        items[k] = result
    require(len(examples) == len(keep) == len(items) == 323, "Scenario count")
    checksum = sources.check_write(
        SCENARIOS,
        encode(
            {
                "parent": proof,
                "curve": CURVE,
                "items": items,
                "execution_allowed": False,
            }
        ),
    )
    sources.check_write(
        Path(__file__).with_name("scenario_pin.py"),
        (
            '"""Historical cost sensitivities, generated independently of the model."""\n\nSNAPSHOT = "'
            + checksum
            + '"\n'
        ).encode(),
    )
    print(checksum, len(items), flush=True)


if __name__ == "__main__":
    from ton_v2 import corpus as c

    sys.addaudithook(c.offline)
    build()
