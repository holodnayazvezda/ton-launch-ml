"""Second-look CLI. Never calls or modifies the production decision."""

from research.ton_v3_plus_horizon import signal
from tonml.core import digest, read, require

from . import second as s

PORT = "fff1e08ca92a1e69068dbc18e3c797d4b750f26fbea5cb579e96c9bb18ca55ec"
RESULT = "5932a70a1ea77870c5d9363021435582c91e7f4705eb22fe2559fe156170c28e"
BENCH = "c50400feb7d0fc803da2e702b052b061372a85d41d767079095abaee0f5db873"
PLAN = "9db9a3dd685fa6ee771548418702c548752aaa4a1c977539b33d3610ae7becfb"


def verify():
    port = read(s.T / "portable.json", PORT)
    plan = read(s.T / "future_plan.json", PLAN)
    require(
        port["code"] == plan["predict"] == digest(s.__file__)
        and plan["signal"] == digest(signal.__file__)
        and port["fit"] == plan["fit"] == s.FIT
        and port["max_score_difference"] < 1e-12,
        "Second-look implementation changed",
    )
    return port


def demo():
    port = verify()
    settings = s.weights()
    examples = read(s.T / "examples.json", port["examples"])
    rows = [s.score(settings, v["launch"], v["events"]) for v in examples]
    require(
        len(rows) == 3
        and rows[0]["group"] == "no_external_interest"
        and rows[1]["group"] == "external_interest"
        and rows[2]["reason"] == "other_fee"
        and not any(r["models_precede_launch"] for r in rows),
        "Examples drift",
    )
    return rows


def summary():
    port = verify()
    metrics = read(s.T / "report.json", RESULT)
    speed = read(s.T / "benchmark.json", BENCH)
    require(
        s.FIT == metrics["fit"] and speed["code"] == port["code"], "Mismatched study"
    )
    return {
        "results": metrics,
        "benchmark": speed,
        "audit": port,
        "fit_sha256": s.FIT,
        "research_only": True,
        "execution_allowed": False,
    }


def describe(q):
    yield "Отдельный прогноз для комиссии 3% · 1 TON · решение +80 с · вход +85 с"
    yield "Обучение на 847 запусках 13–27 декабря. Проверка на 606 из 660 запусков 28–31 декабря."
    yield "Ошибка Брайера прогноза чистого плюса. Сравнение с фиксированной частотой из обучения."
    for h in ("1799", "245"):
        z = q["results"]["clocks"][h]
        c = z["counts"]
        scores = z["metrics"]["positive"]["all"]
        b = scores["constant"]["brier"]
        f = scores["ridge"]["brier"]
        kind = "Основная проверка" if h == "1799" else "Дополнительная проверка"
        yield f"{kind} · выход +{h} с · {b:.6f} → {f:.6f} · ошибка {f / b - 1:+.2%}"
        yield f"  Из {c['attempts']} попыток в плюсе {c['plus']}, рост ≥20% у {c['nominal_up20']}, отказов {c['miss']}, неизвестных выплат {c['unknown']}."
    perf = q["benchmark"]["timing"]
    yield f"Скорость на архиве · {perf['n']} вызовов · p99 {perf['p99_ms']:.2f} мс · максимум {perf['max_ms']:.2f} мс."
    yield "Эффект в основной проверке почти нулевой. Короткий срок — отдельная гипотеза."
    yield "Плюсовых случаев мало. Полное списание при неизвестной выплате завышает число крупных потерь."
    yield "Второй прогноз не меняет решение V3. Прибыльность торговли не доказана."


def run(args, output):
    if args.report:
        q = summary()
        output(q, describe(q), args.json)
        return
    if args.files:
        verify()
        rows = [s.Session().one(*args.files[0])]
    else:
        rows = demo()
    info = {
        "rows": rows,
        "archived_example": not args.files,
        "execution_allowed": False,
    }
    lines = (
        []
        if args.files
        else ["Исторические примеры с заменой адресов. Прогноз вычисляется заново."]
    )
    lines.extend(s.describe(rows))
    if args.files:
        lines.append(
            "По локальным файлам нельзя подтвердить полноту последних секунд или время доставки."
        )
    output(info, lines, args.json)
