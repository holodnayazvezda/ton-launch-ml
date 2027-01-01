"""Age-80, all-size probability diagnostics, with ordinary fee geometry."""

from __future__ import annotations

import time

from research.ton_v3_plus_curve import hurdle
from research.ton_v3_plus_horizon.signal import classify80
from tonml.core import digest, read, require

from . import ordinal_pin, partition, second, second_view
from .sources import HOME

ROOT = HOME / "ordinal"
RULE = "b8be1c2da9f1f385fe5889df87e05cae37a335b7236ed670013391bb762dee3e"
RESULT = "7fcc66f7a835a38a5265a496c6e399f069c587e0a7edc1e2d99ef53c3cab9e93"
CURVE = "ae4c14ed13650d5f2317adb480f510715f6283e65ffa96695fb2194f8d447fe4"


def load():
    second_view.verify()
    version = read(ROOT / "partition/rule.json", RULE)
    require(
        version["model"] == ordinal_pin.WEIGHTS
        and version["operator"] == digest(partition.__file__)
        and version["future"] == second_view.PLAN
        and CURVE == digest(hurdle.__file__),
        "Different grid model",
    )
    return read(ROOT / "fit.json", ordinal_pin.WEIGHTS), version["issued_ns"]


def cost(view, stake):
    """External gross payment required to break even after full stated costs."""
    if view is None:
        return None
    h = hurdle.solve(view, stake, hurdle.STRESS)
    if h.flat_net is None:
        return {"status": h.status, "flat_net_nt": None, "break_even_nt": None}
    q = view
    x = q.alpha - q.supply - h.held_raw
    y = q.beta + q.raised + h.own_credit
    base = hurdle.BASE
    fee = base + q.base_fee_bps

    def net(amount):
        inflow = amount * base // fee
        taken = x * inflow // (y + inflow)
        gross = (y + inflow) * h.held_raw // (x - taken + h.held_raw)
        return gross * base // fee - stake - hurdle.STRESS

    require(net(0) == h.flat_net < 0, "Roundtrip arithmetic")
    hi = hurdle.ceildiv(h.max_external_credit * fee, base)
    floor = None
    if net(hi) >= 0:
        lo = 0
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if net(mid) >= 0:
                hi = mid
            else:
                lo = mid
        floor = hi
        require(
            net(hi) >= 0 > net(hi - 1)
            and (h.required_payment is None or hi <= h.required_payment),
            "Not minimal",
        )
    return {
        "status": h.status,
        "flat_net_nt": h.flat_net,
        "flat_net_fraction": h.flat_net / stake,
        "break_even_nt": floor,
        "payment_plus20_nt": h.required_payment,
    }


def snapshot(launch, tape):
    p = launch["parameters"]
    keys = ("alpha", "beta", "on_sell_supply", "raising_funds", "base_fee_bps")
    state = {k: p[k] for k in keys}
    x = tape[-1]["circulating_supply_raw"] if tape else 0
    y = tape[-1]["raised_funds_nanoton"] if tape else 0
    if (
        (tape and tape[-1]["graduated"])
        or x >= p["on_sell_supply"]
        or y >= p["raising_funds"]
    ):
        return None
    return hurdle.Snapshot(**state, supply=x, raised=y, graduated=False)


def evaluate(bundle, launch, tape):
    model, issued = bundle
    start = launch["activation_utc"]
    fee = launch["parameters"]["base_fee_bps"]
    require(
        all(
            v["account"] == launch["account"] and start <= v["event_utc"] < start + 80
            for v in tape
        ),
        "Late/foreign",
    )
    base = {
        "token_sha256": second.ident(launch["account"]),
        "activation_utc": start,
        "clock": [80, 85, 245],
        "fee_bps": fee,
        "model": ordinal_pin.WEIGHTS,
        "projection": RULE,
        "training_and_rule_before_launch": issued < start * 10**9,
        "execution_allowed": False,
        "trading_signal": False,
        "calibration_certified": False,
        "coverage_proved": False,
        "research_only": True,
        "by_nanoton": None,
    }
    if fee != 300:
        return {**base, "reason": "other_fee"}
    owner = launch["request_sender"]
    state = classify80(
        start, owner, launch["parameters"], tape, covered_until=start + 80
    )
    if state["status"] != "ok":
        return {**base, "reason": state["status"]}
    if state["group"] not in ("external_interest", "no_external_interest"):
        return {**base, "reason": state["group"]}
    v = second.features(start, owner, tape, state)
    resolved = partition.view(model, v)
    view = snapshot(launch, tape)
    for k, q in resolved.items():
        q["on_boundary"] = [name for name, x in q.items() if x == 0 or x == 1]
        q["single_buy_scenario"] = cost(view, int(k))
    return {**base, "reason": None, "group": state["group"], "by_nanoton": resolved}


class Session:
    def __init__(self):
        import ton_final_core as core

        self.adapter = core.adapter()
        self.bundle = load()

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            l, events, files = second.ingest(self.adapter, factory, prefix, expected)
            r = evaluate(self.bundle, l, events)
        except Exception:  # noqa: BLE001 - malformed pages contain untrusted text
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        r.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if r["over_budget"]:
            r.update(reason="local_timeout", by_nanoton=None)
        return r


def demo():
    bundle = load()
    src = read(second.T / "examples.json", second_view.verify()["examples"])
    return [evaluate(bundle, r["launch"], r["events"]) for r in src]


def summary():
    load()
    report = read(ROOT / "partition/report.json", RESULT)
    require(
        report["model"] == ordinal_pin.WEIGHTS and report["rule"] == RULE,
        "Changed summary",
    )
    return report


def percent(x):
    if x == 0:
        return "0*"
    if 0 < x < 0.0001:
        return "<0.01%"
    if x == 1:
        return "100%*"
    if 0.9999 < x < 1:
        return ">99.99%"
    return f"{x:.2%}"


def describe(rows):
    yield "Диагностика по четырём суммам · решение +80 с · вход +85 с · выход +245 с"
    for r in rows:
        slug = r["token_sha256"][:12]
        time_text = (
            f" · {r['local_inference_ns'] / 1e6:.2f} мс"
            if "local_inference_ns" in r
            else ""
        )
        if r["reason"]:
            yield f"{slug} · нет оценки · {second.REASONS[r['reason']]}{time_text}"
            continue
        seen = "есть" if r["group"] == "external_interest" else "нет"
        yield f"{slug} · комиссия 3% · покупки с других адресов {seen}{time_text}"
        yield "  TON    Плюс    ≥+20%    Отказ   Неизв.   Убыток¹   Стресс²  Без спроса³   В ноль³"
        for k, risk in r["by_nanoton"].items():
            quote = risk["single_buy_scenario"] or {}
            flat = (
                "—"
                if quote.get("flat_net_nt") is None
                else f"{quote['flat_net_fraction']:+.2%}"
            )
            threshold = (
                "—"
                if quote.get("break_even_nt") is None
                else f"{quote['break_even_nt'] / 1e9:.2f}"
            )
            vals = [
                percent(risk[key])
                for key in (
                    "positive",
                    "nominal20",
                    "miss",
                    "unresolved",
                    "loss_known_joint",
                    "loss20",
                )
            ]
            yield f"{int(k) / 1e9:5g} {vals[0]:>7} {vals[1]:>8} {vals[2]:>8} {vals[3]:>8} {vals[4]:>9} {vals[5]:>9} {flat:>12} {threshold:>10}"
    yield "¹ Вероятность известной нижней границы убытка от 20% на попытку."
    yield "² Убыток¹ плюс неопределённые выплаты. Эти выплаты симулятор целиком списывает."
    yield "³ Продажа без других сделок и платёж другого покупателя в TON для безубыточности."
    yield "  В этом расчёте цена до входа постоянна, нет миграции и партнёрской комиссии."
    yield "Плюс учитывает дополнительные расходы. Порог +20% номинальный."
    yield "Звёздочка означает границу модели. Даже при 0* событие возможно."
    yield "Суммы сравниваются по отдельности. Модель не открывает позиции."


def report_text(q):
    m = q["modes"]["pre_entry"]
    yield "Второй прогноз для тарифа 3% · 28–31 декабря · 606 запусков · 2 424 сценария"
    yield "  TON   В плюсе    ≥+20%     Отказ    Неизв.    Убыток¹    Стресс²"
    for k in partition.SIZES:
        c = q["by_size"][str(k)]["observed"]
        yield f"{k / 1e9:5g} {c['positive']:>9} {c['nominal20']:>8} {c['miss']:>9} {c['unresolved']:>9} {c['loss_known_joint']:>10} {c['loss20']:>10}"
    yield "¹ Известная нижняя граница результата ≤−20%. ² С учётом полных списаний."
    yield f"Плюс хотя бы при одной сумме у {m['unique_positive']} из {m['tokens']} запусков."
    avg = m["mean_brier"]
    yield f"Средняя ошибка Брайера по шести событиям · константа {avg['constant']:.6f} · отдельные оценки {avg['separate']:.6f} · согласованные {avg['projected']:.6f}."
    yield "Это исследовательское сравнение на уже изученных данных. Прибыльность не подтверждена."


def run(args, output):
    if args.report:
        q = summary()
        output(q, report_text(q), args.json)
    else:
        rows = [Session().one(*args.files[0])] if args.files else demo()
        lines = (
            []
            if args.files
            else ["Исторические примеры с заменой адресов. Оценки пересчитаны."]
        )
        lines.extend(describe(rows))
        if args.files:
            lines.append(
                "По локальным файлам нельзя подтвердить полноту последних секунд или время доставки."
            )
        output(
            {
                "rows": rows,
                "archived_example": not args.files,
                "execution_allowed": False,
            },
            lines,
            args.json,
        )
