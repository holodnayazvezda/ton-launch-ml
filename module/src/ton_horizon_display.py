"""Human-readable probabilities with a verified standard-library-only example."""

from __future__ import annotations

import math

import ton_horizon_model as model
from tonml.core import digest, iso, read, require

EXAMPLE = model.HOME / "example"
PIN = "d03d0e5a97e120a6787d7c9127403f63b99f38f6e1502de65dc4a219ca24e8b5"
RELEASE = "ba9e03f64e5525fe854c3c6f9c3b024e10d96dd36b0b05bb507e3b6adecb9980"
TITLE = "TON · прогноз по сумме и сроку · только наблюдение"


def demo():
    x = read(EXAMPLE / "answer.json", PIN)
    require(
        x["timeliness_verified"] is False
        and set(x["files"]) == {"factory.bin", "prefix.bin"}
        and all(digest(EXAMPLE / k) == h for k, h in x["files"].items()),
        "Изменён пример",
    )
    return x["prediction"]


def percent(cell, t):
    z = cell["p_up20"][str(t)]
    require(set(z) == set(model.OUTPUTS), "Неполный набор прогнозов")
    p = z["transition"]
    if cell["status"] == "blocked":
        require(all(v == 0 for v in z.values()), "Ошибка блокировки")
        return "блок."
    if cell["status"] == "unavailable":
        require(all(v is None for v in z.values()), "Ошибка пропуска")
        return "—"
    require(
        cell["status"] == "ok"
        and all(
            type(v) in (float, int) and math.isfinite(v) and 0 < v < 1
            for v in z.values()
        )
        and (t != 80 or len(set(z.values())) == 1),
        "Ошибка вероятности",
    )
    if p * 100 < 0.001:
        return "<0,001%"
    if p * 100 > 99.999:
        return ">99,999%"
    return f"{100 * p:.3f}%".replace(".", ",")


def human(answer, origin="Наблюдение"):
    require(
        answer["schema"] == model.SCHEMA
        and answer["model"] == RELEASE
        and all(
            answer[k] is v if type(v) is bool else answer[k] == v
            for k, v in model.SAFE.items()
        )
        and answer["conditional_payout"] is True
        and answer["target_percent"] == 20
        and answer["decision_s"] == 15
        and answer["entry_s"] == 20
        and answer["price_cap_bps"] == 500
        and tuple(answer["exits"]) == model.TIMES
        and set(answer["profiles"]) == set(model.STAKES),
        "Неизвестный прогноз",
    )
    lines = [
        TITLE,
        f"{origin} · {iso(answer['t0'])} · {answer['token_sha256'][:12]}",
        "Шанс получить от +20% к сумме входа после расходов",
        "Первые 15 с · вход +20 с · допуск цены 5% · выплата условная",
        "",
        f"{'Сумма, TON':<12}"
        + "".join(f"{'+' + str(h) + ' с':>12}" for h in model.TIMES),
    ]
    for s, caption in zip(model.STAKES, ("0,1", "0,5", "1", "2"), strict=True):
        cell = answer["profiles"][s]
        require(cell["stake_nanoton"] == int(s), "Перепутаны суммы")
        lines.append(
            f"{caption:<12}" + "".join(f"{percent(cell, h):>12}" for h in model.TIMES)
        )
    return "\n".join(
        [
            *lines,
            "",
            "Сроки считаются с запуска токена. Блок. — вход исключён.",
            "Прочерк означает, что расчёт недоступен. Вероятности не складываются.",
            "Каждый столбец предполагает продажу в один указанный момент.",
            "Полнота данных и фактическое исполнение не подтверждены.",
        ]
    )
