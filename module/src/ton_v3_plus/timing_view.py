"""Published diagnostics for the waiting-time experiment. No trading logic."""

from tonml.core import read, require

from .sources import HOME

OUT = HOME / "timing80"
REPORT = "aeb50fd05fabc79991a2ad56d6081e07bec7d93fad6de67e5e92f0cca1da46f2"
OPERATOR = "a0af9c0967cf4a68542f63de1e3ceb55777fe563ccafdf4e32548e4d1a62e5f5"


def report():
    q = read(OUT / "report.json", REPORT)
    require(
        q["operator"] == OPERATOR
        and q["sample"] == "record"
        and not q["metrics"]["timing_display_pass"]
        and not q["promotion"]
        and not q["execution_allowed"],
        "Incorrect timing report",
    )
    return q


def describe(q):
    m = q["metrics"]
    arms = m["arms"]
    timing = arms["same_total"]["timing"]
    yield "Время первой покупки с другого адреса · история 606 запусков, отсчёт от условного входа на +85 с."
    yield "Секунд     Факт      Доля     Прогноз по общей кривой"
    for sec in sorted(timing, key=int):
        r = timing[sec]
        yield f"{sec:>6}     {r['count']:4d}    {r['observed']:6.2%}               {r['predicted']:6.2%}"
    yield f"Ошибка по 160 срокам · общая кривая {arms['same_total']['mean_rps']:.6f}, индивидуальная {arms['timed']['mean_rps']:.6f}."
    yield "Эффект пропадает без десяти создателей. Модель не выбирает момент покупки."
