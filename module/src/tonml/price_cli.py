"""An offline command line for a probability by stake and target price. No brokerage or wallet."""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from . import price as p
from .core import HOME, ROOT, TON, encode, read, require
from .inference import decode
from .serving import records

DEMO = ROOT / "examples/ton_ml_latest.json"


def literal(value):
    if not re.fullmatch(r"[0-9]{1,14}(?:[.][0-9]{1,30})?", value) or Fraction(value) <= 0:
        raise argparse.ArgumentTypeError("A positive decimal number is required")
    return Fraction(value)


def nanos(value):
    fraction = literal(value) * TON
    if fraction.denominator != 1 or not p.curve.MIN_SIZE <= fraction <= p.curve.MAX_SIZE:
        raise argparse.ArgumentTypeError("Use 0.01 to 25 TON with no more than nine decimal places.")
    return int(fraction)


def arguments(modes):
    scenario = modes.add_parser(
        "prices", help="probabilities by stake, price at +245 and peak price before +245 s"
    )
    scenario.add_argument("--amounts", type=nanos, nargs="+", default=list(p.SIZES[:5]), metavar="TON")
    scenario.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[20, 50, 100, 300],
        metavar="PCT",
        help="ordered positive percent targets; net >0 is always included",
    )
    scenario.add_argument(
        "--target-price",
        type=literal,
        nargs="+",
        default=[],
        metavar="TON",
        help="price per million jettons, requires --decimals",
    )
    scenario.add_argument("--decimals", type=int, help="verified number of jetton decimal places")
    limits = scenario.add_mutually_exclusive_group()
    limits.add_argument(
        "--max-entry-price",
        type=literal,
        metavar="TON",
        help="absolute average buy price ceiling per million, requires --decimals",
    )
    limits.add_argument(
        "--cap-bps", type=int, default=500, help="ceiling over marginal price at +60, default 500 bp"
    )
    grid = scenario.add_mutually_exclusive_group()
    grid.add_argument(
        "--entry-prices",
        type=literal,
        nargs="+",
        help="compare absolute buy caps in TON per million jettons",
    )
    grid.add_argument(
        "--entry-bps",
        type=int,
        nargs="+",
        help="compare buy caps relative to spot at +60, in basis points",
    )
    study = scenario.add_mutually_exclusive_group()
    study.add_argument("--run", type=Path, help="output of train-prices")
    study.add_argument("--base", action="store_true", help="use the frozen v3.1-only control")
    scenario.add_argument("--input", help="first minute JSON or - for stdin; defaults to a real example")
    output = scenario.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--jsonl", action="store_true")
    check = modes.add_parser(
        "price-report", help="compare held-out probability error by period and level"
    )
    check.add_argument("--run", type=Path)
    check.add_argument(
        "--verify", action="store_true", help="audit all local inputs, forecasts and metrics"
    )
    check.add_argument("--json", action="store_true")
    train = modes.add_parser(
        "train-prices", help="refit all stake and target-price distributions on CPU"
    )
    train.add_argument("--out", type=Path)


def percent(x):
    if x is None:
        return "—"
    if 0 < x < 0.0001:
        return "<0.01%"
    return f"{100 * x:.2f}%"


def flag(item):
    if item.get("hits") == 0:
        return "—"
    return percent(item["p"]) + ("*" if item["thin"] and item["p"] is not None else "")


def show(r):
    from .roundtrip import print_scenarios

    print("TON · Uranus v3.1 · первая минута", r["decision"])
    if r["status"] != "ok":
        print("Котировка недоступна.", r["reason"])
        return
    print(
        f"Модель {r['version']}, обучение на {r['fit_n']} запусках. Капитализация по кривой {r['market_cap_ton']:.4f} TON."
    )
    if r["spot_ton"] is not None:
        print(f"Цена в +60 с до комиссий {r['spot_ton']:.10g} TON за миллион жетонов.")
    print("Цена без собственной сделки. Касание с +65 до +245 с, конечная цена перед +245 с.")
    print("Изменение  TON за миллион    Касание    В конце")
    for item in r["prices"]:
        target = "—" if item["target_ton"] is None else f"{item['target_ton']:.9g}"
        print(
            f"{item['relative_change_pct']:+8.2f}%  {target:>14s}  {flag(item['peak']):>9s}  {flag(item['final']):>9s}"
        )
    if all("flat_quote" in row or not row["eligible"] for row in r["amounts"]):
        print_scenarios(r["amounts"])
    print("Результат по котировке после расходов. Покупка в +65 с, продажа в +245 с.")
    labels = r["levels"]
    names = ["Плюс" if i == 0 else f"+{i}%" for i in labels]
    print("Вход TON  " + " ".join(f"{n:>10s}" for n in names) + "   −20%/нет цены   Среднее¹ TON")
    for item in r["amounts"]:
        size = item["amount_nanoton"] / TON
        display = f"{size:.10g}" + ("!" if item.get("stress_only") else "")
        if not item["eligible"]:
            print(display, "недоступно", item["reason"])
            continue
        scores = " ".join(f"{flag(item['net_levels'][str(i)]):>10s}" for i in labels)
        print(
            f"{display:>8s}  {scores} {percent(item['p_loss20_or_unavailable']):>14s}    {item['capped_mean_ton']:+11.6f}"
        )
    price = (
        f"{r['cap_ton']:.10g} TON за миллион"
        if r["cap_ton"] is not None
        else f"{r['cap_ratio']:.6g} × цена в +60 с"
    )
    print(f"Ограничение средней цены входа в +65 с до {price}.")
    print("Вход TON    Котировка в лимите     Плюс среди аналогов²")
    for item in r["amounts"]:
        if not item["eligible"]:
            continue
        level = item["net_levels"]["0"]
        mark = "*" if level["conditional_thin"] and level["p_given_cap"] is not None else ""
        print(
            f"{item['amount_nanoton'] / TON:8.10g} {percent(item['p_entry_at_or_below_cap']):>20s} {percent(level['p_given_cap']) + mark:>24s}"
        )
    if r.get("entry_grid"):
        print("Вероятность уложиться в лимит к +65 с. Суммы покупки по столбцам, TON.")
        print(
            "Лимит к цене +60 с   TON за миллион   "
            + " ".join(f"{row['amount_nanoton'] / TON:>10.9g}" for row in r["amounts"])
        )
        for scenario in r["entry_grid"]:
            value = "—" if scenario["target_ton"] is None else f"{scenario['target_ton']:.10g}"
            print(
                f"{scenario['ratio']:>14.7g}×     {value:>14}    "
                + " ".join(f"{percent(x):>10s}" for x in scenario["probabilities"])
            )
    print("¹ Выигрыш ограничен ставкой, отсутствие цены учтено как потеря ставки и расходов.")
    print(
        "² Доля плюсов у похожих запусков с ценой в лимите. Шанс самой котировки оценивает отдельная модель."
    )
    print("* Мало подтверждающих примеров. ! Свыше 1 TON — только проверка чувствительности.")
    if any(item.get("outside_curve_bound") for item in r["prices"]) or any(
        item.get("below_minimum") for item in r["amounts"]
    ):
        print("Недостижимая в рамках ограничений кривой цель помечена прочерком.")
    print("За весь цикл дополнительно учтено 0,006967256 TON. Реальное исполнение не подтверждено.")


def explain_limits(prefix, r, options):
    """Report support exceptions separately. The registered forecast matrices remain unchanged."""
    from . import price_limits as lim

    bound = lim.limit(prefix)
    r["curve_bound"] = bound
    spot = p.spot_fraction(prefix, options.decimals if options.decimals is not None else 9)
    cap = (
        options.max_entry_price / spot
        if options.max_entry_price is not None
        else Fraction(10000 + options.cap_bps, 10000)
    )
    for row in r["amounts"]:
        if not row["eligible"]:
            continue
        floor = lim.entry_floor(bound, row["amount_nanoton"])
        row["entry_floor"] = floor
        row["below_minimum"] = lim.below(floor, cap.numerator, cap.denominator)
        if row["below_minimum"]:
            row["raw_p_entry_at_or_below_cap"] = row["p_entry_at_or_below_cap"]
            row["p_entry_at_or_below_cap"] = 0.0
            row["raw_entry_cap_ess"] = row["entry_cap_ess"]
            row["entry_cap_ess"] = 0.0
            for event in row["net_levels"].values():
                event["raw_p_given_cap"] = event["p_given_cap"]
                event["p_given_cap"] = None
                event["conditional_thin"] = True
    ratios = [Fraction(100 + i, 100) for i in options.levels] + [v / spot for v in options.target_price]
    for item, ratio in zip(r["prices"], ratios, strict=True):
        invalid = lim.exceeds(bound, ratio.numerator, ratio.denominator)
        item["outside_curve_bound"] = invalid
        if invalid:
            for endpoint in ("peak", "final"):
                event = item[endpoint]
                event["smoothed_p"] = event["p"]
                event["p"] = None


def attach_entry(report, prefix, opts, bundle):
    """Keep empirical conditional estimates and the independent quote model separate."""
    from . import entry_model as em

    result = em.forecast(
        prefix,
        *bundle,
        amounts=opts.amounts,
        limit_bps=opts.cap_bps,
        cap_ton=opts.max_entry_price,
        decimals=opts.decimals,
    )
    require(
        result["status"] == "ok"
        and result["jetton"] == report["jetton"]
        and not result["execution_allowed"],
        "Mismatched first minute for the entry quote",
    )
    report["entry_model_sha256"] = result["model_sha256"]
    report["p_reserves_unchanged_to_entry"] = result["p_unchanged"]
    for row, entry in zip(report["amounts"], result["amounts"], strict=True):
        require(
            entry["amount_nanoton"] == row["amount_nanoton"]
            and bool(entry["eligible"]) == row["eligible"],
            "Inconsistent entry stake",
        )
        if not row["eligible"]:
            continue
        row["analog_p_entry_at_or_below_cap"] = row["p_entry_at_or_below_cap"]
        row["p_entry_at_or_below_cap"] = entry["p_entry_at_or_below_cap"]
        row["entry_limit_validated_grid"] = entry["validated_grid"]
        row["current_within_cap"] = entry["current_within_cap"]
        row["entry_thin"] = entry.get("thin")
        if not row["p_entry_at_or_below_cap"]:
            for value in row["net_levels"].values():
                value["p_given_cap"] = None
                value["conditional_thin"] = True
    if not opts.entry_prices and not opts.entry_bps:
        return
    require(not opts.entry_prices or opts.decimals is not None, "Use --decimals for --entry-prices")
    spot = p.spot_fraction(prefix, opts.decimals) if opts.decimals is not None else None
    if opts.entry_bps:
        require(all(-10000 < z <= 100000 for z in opts.entry_bps), "Price caps must be positive")
        ratios = [Fraction(10000 + z, 10000) for z in opts.entry_bps]
    else:
        ratios = [v / spot for v in opts.entry_prices]
    require(
        len(ratios) <= 16 and ratios == sorted(set(ratios)),
        "Enter up to 16 distinct increasing entry caps",
    )
    caps = [z.as_integer_ratio() for z in ratios]
    distribution = em.weights(bundle[0], p.market_inputs(prefix))
    state = em.state(prefix)
    grid = []
    for size in opts.amounts:
        rates = [
            r["p_entry_at_or_below_cap"] for r in em.evaluate(bundle[0], distribution, state, size, caps)
        ]
        require(
            all(q is None for q in rates)
            or (all(q is not None for q in rates) and rates == sorted(rates)),
            "Nonmonotonic entry limits",
        )
        grid.append(rates)
    report["entry_grid"] = [
        dict(
            ratio=float(z),
            target_ton=float(z * spot) if spot is not None else None,
            probabilities=[row[j] for row in grid],
        )
        for j, z in enumerate(ratios)
    ]


def predict(opts):
    from . import entry_model, ladder, roundtrip

    folder = opts.run / "release" if opts.run else None
    if opts.base or (not folder and not p.FROZEN):
        from .price_control import frozen
        from .price_guard import issued

        doc = issued()
        model, sha = frozen(doc)[0], doc["weights"]
    else:
        model, sha = p.load(folder)
    reference = ladder.load()
    entry_bundle = entry_model.load()
    levels = [0, *opts.levels]
    require(
        levels == sorted(set(levels)) and levels[0] == 0, "Enter distinct, increasing positive levels"
    )
    source = opts.input or DEMO
    stream = sys.stdin.buffer if source == "-" else open(source, "rb")
    try:
        n = 0
        for line in records(stream, opts.jsonl):
            prefix = decode(line)
            report = p.forecast(
                prefix,
                model,
                sha,
                amounts=opts.amounts,
                levels=levels,
                price_levels=opts.levels,
                targets_ton=opts.target_price,
                decimals=opts.decimals,
                cap_ton=opts.max_entry_price,
                limit_bps=opts.cap_bps,
            )
            report.update(levels=levels, prefix_sha256=sha256(encode(prefix)).hexdigest())
            if not p.curve.decision(prefix, 100_000_000)["eligible"]:
                report.update(
                    status="unavailable", reason="outside_training_eligibility", amounts=[], prices=[]
                )
            if report["status"] == "ok":
                explain_limits(prefix, report, opts)
                attach_entry(report, prefix, opts, entry_bundle)
                for item in report["amounts"]:
                    size = item["amount_nanoton"]
                    item["flat_quote"] = roundtrip.describe(prefix, size, decimals=opts.decimals)
                    if size in ladder.SIZES and item["eligible"]:
                        alt = ladder.forecast(prefix, *reference, size_nanoton=size)
                        item["ladder_comparison"] = alt["probabilities"]
            if opts.json or opts.jsonl:
                print(encode(report, pretty=not opts.jsonl).decode().strip(), flush=True)
            else:
                show(report)
            n += 1
        require(n, "No observations")
    finally:
        if source != "-":
            stream.close()


def scores(card):
    from .price_assess import show as show_performance

    show_performance(card)
    chosen = card["reports"][card["selected"]]
    print("Уровни на 1 TON. Касание и цена в конце считаются отдельно от доходности.")
    print("Порог     Плюсов    AP    Ожидалось   Касаний   В конце")
    levels = chosen["all"]["levels"]
    for pct in p.LEVELS:
        row = levels[p.column(TON, pct)]
        peak = levels.get("peak_" + str(pct), {}).get("positive", "—")
        end = levels.get("final_" + str(pct), {}).get("positive", "—")
        label = ">0%" if not pct else f"+{pct}%"
        print(
            f"{label:6}  {row['positive']:7d}  {row['ap']:.4f}  {row['n'] * row['mean_p']:9.1f}  {peak:>8}   {end:>7}"
        )
    print("Оценка на изученных исторических периодах. Возможность исполнения не проверена.")


def train(out):
    from .price_assess import deliver
    from .price_fit import train as fit

    root = out or HOME / "runs" / datetime.now(timezone.utc).strftime("prices_%Y%m%dT%H%M%S_%fZ")
    require(not root.exists(), "Choose a new directory for the study")
    for tag in p.TAGS:
        fit(tag, root / "fits" / tag)
    doc = deliver(root, build=True)
    scores(doc)
    print("Обучение завершено.", root)


def main(opts):
    if opts.action == "prices":
        predict(opts)
    elif opts.action == "train-prices":
        train(opts.out)
    else:
        folder = opts.run or p.BASE
        if opts.verify:
            from .price_assess import deliver

            card = deliver(folder)
        else:
            p.load(folder / "release" if opts.run else None)
            meta = read(folder / "release/release.json")
            card = read(folder / "release/report.json", meta["report_sha256"])
        if opts.json:
            print(encode(card, pretty=True).decode().strip())
        else:
            scores(card)
