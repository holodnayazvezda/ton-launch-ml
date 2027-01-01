"""Archive and human display with standard-library Python only."""

from __future__ import annotations

import ton_risk_release as release
from tonml.core import iso, read, require

model = release.model

EXAMPLE = "6e504f83780250b56d5b14cfa5f9ab1e2ce20c29ab27fbf5c23018c758c738c0"
STAKES = model.prefix.STAKES
LABELS = (
    "Нет входа",
    "Неясный исход",
    "Убыток от 20%",
    "Нижняя оценка ≤ 0¹",
    "Прибыль до 20%²",
    "Прибыль от 20%",
)
TITLE = "TON Risk · 15 секунд · без заявок и доступа к средствам"


def human(answer):
    history = answer.get("historical_only", False)
    text = [
        TITLE,
        ("Архивный расчёт" if history else "Наблюдение")
        + f" · {iso(answer['t0'])} · {answer['token_sha256'][:12]}",
    ]
    if history:
        text.append(
            f"Метки обучения доступны по {iso(answer['as_of'])} · это пример из истории"
        )
    else:
        text.append(
            f"Возраст обучения {answer['training_age_seconds'] / 86400:.1f} дня"
        )
    text += ["Вход +20 с · выход +80 с · допуск 5% · расходы учтены", ""]
    for law, title in (
        ("conditional", "С условной выплатой"),
        ("ordinary", "Строгая проверка выплаты"),
    ):
        text += [
            title,
            f"{'Размер в TON':<23}"
            + "".join(f"{z:>11}" for z in ("0,1", "0,5", "1", "2")),
        ]
        for j, label in enumerate(LABELS):
            values = []
            for stake in STAKES:
                v = answer["profiles"][stake]
                if v["status"] == "ok":
                    model.smooth.check(v[law])
                    number = v[law][j] * 100
                    values.append(
                        "<0,001%"
                        if 0 < number < 0.001
                        else f"{number:.3f}%".replace(".", ",")
                    )
                else:
                    values.append("блок." if v["status"] == "blocked" else "—")
            text.append(f"{label:<23}" + "".join(f"{v:>11}" for v in values))
        text.append("")
    return "\n".join(
        [
            *text,
            "¹ Кроме подтверждённых убытков от 20%. ² По нижней границе, строго меньше 20%.",
            "Неясный исход означает нехватку доказательств в симуляции. Это не оценка скама.",
            "«блок.» — вход запрещён фильтром. «—» — размер недоступен.",
        ]
    )


def demo():
    v = read(release.OUT / "example.json", EXAMPLE)
    require(
        v["source"] == release.TRIAL
        and v["historical_only"] is True
        and v["execution_allowed"] is False
        and v["as_of"] < v["t0"]
        and set(v["profiles"]) == set(STAKES),
        "Пример повреждён",
    )
    return v
