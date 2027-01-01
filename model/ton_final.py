"""Локальная модель TON для новых запусков на Uranus v3.1. Работа без сети или сделок."""

from __future__ import annotations

import argparse
import contextlib
import re
import stat
import sys
from pathlib import Path

import ton_final_batch as batch
import ton_final_calibration as calibration
import ton_final_core as core
import ton_final_history as history
import ton_final_journal as journal
import ton_final_runtime as runtime
from tonml.core import encode, iso, utc

load = runtime.load
Reject = runtime.Reject
VERSION = "TON Final 2026.12.30"


def data_line(result):
    print(encode(result).decode().rstrip(), flush=True)


def human(record):
    when = iso(record["t0"])
    label = record["token_sha256"][:12]
    count = record["observations"]
    yield f"{when}   {label}   чтений {count}"
    if record["status"] == "conflict":
        yield "  Пропуск. Состав или порядок транзакций различается."
        return
    yield (
        f"  Транзакций {record['transactions']}, сделок {record['trades']}, "
        f"сторонних покупателей с заявкой {record['first_buyers']}"
    )
    yield "     TON      рост ≥20%   при задержках    убыток ≥20%   без входа"
    for k in core.KEYS:
        row = record["profiles"][k]
        prefix = f"  {int(k) / 1e9:6.1f}"
        if row["status"] != "ok":
            yield (
                prefix
                + "      "
                + (
                    "вход заблокирован"
                    if row["status"] == "blocked"
                    else "нет котировки"
                )
            )
            continue
        vals = [
            row["p_up20"],
            row["p_up20_delay_5_10"],
            row["events"][core.EVENTS[2]],
            row["events"][core.EVENTS[0]],
        ]
        yield prefix + "".join(
            f"{v * 100:{w}.3f}%" for v, w in zip(vals, (13, 15, 14, 11), strict=True)
        )
    ctx = record.get("issuer_history")
    if ctx:
        if ctx["status"] == "counts_only":
            yield (
                f"  В архиве у этого адреса {ctx['launches']} прошлых запусков, "
                f"с крупным убытком хотя бы при одной сумме — {ctx['severe_at_any_size']}."
            )
        elif ctx["status"] == "expired":
            yield "  История создателей устарела."
        elif ctx["status"] == "no_prior_observations":
            yield "  В доступной части архива нет прошлых запусков этого адреса."


def metric(x):
    return "н/д" if x is None else f"{x:.5f}"


def describe(r):
    yield f"Проверка по времени   {r['first']} — {r['last']}"
    yield f"Запусков {r['calendar']}, с доступной суммой {r['active']}, вариантов {r['eligible_profiles']}."
    v = r["launches_with_success"]
    yield f"Рост ≥20% при одной или нескольких суммах у {v['gain']} запусков, при всех задержках у {v['robust']}."
    yield "     TON   доступно   рост ≥20%   AP роста    Brier   при задержках"
    for k in core.KEYS:
        row = r["gain"]["per_size"][k]
        h = r["robust"]["per_size"][k]
        yield (
            f"  {int(k) / 1e9:6.1f} {row['eligible']:10} {row['hits']:10} "
            f"{metric(row['ap']):>10} {row['brier']:8.5f} {h['hits']:14}"
        )
    yield f"Средняя AP по четырём суммам {metric(r['gain']['mean_ap'])}, log loss {r['gain']['log_loss']:.6f}."
    if r["seven"]:
        yield f"Семь исходов, log loss {r['seven']['log_loss']:.6f}, Brier {r['seven']['brier']:.6f}."
    top = r["gain"]["top_one_percent"]
    yield f"Лучший 1% задним числом — {top['gain']} из {top['n']}."
    z = r["gain"]["lagged_top"]
    yield (
        f"Порог по прошлым дням — {z['gain']} из {z['n']}, "
        f"при всех задержках {z['robust']}, убыток ≥20% у {z['severe']}."
    )
    yield "Историческая симуляция с условной выплатой. Данные уже использовались при разработке."


def information():
    doc = runtime.selection()
    return {
        "version": VERSION,
        "model_sha256": runtime.MODEL,
        "venue": doc["market"],
        "architecture": "Prefix + Request + Levels + Risk + Delay",
        "terms": core.TERMS,
        "events": list(core.EVENTS),
        "stakes_nanoton": list(map(int, core.KEYS)),
        "base_weights_available_utc": iso(doc["model_valid_from_ns"] // core.NS),
        "training_cutoffs_utc": {k: iso(v) for k, v in doc["training_until"].items()},
        "history_snapshot_utc": iso(runtime.read_counts()["cutoff"]),
        "latest_history_end_exclusive": iso(
            runtime.read_counts()["latest_launch_exclusive"]
        ),
        "candidate_weights_applied": False,
        **core.SAFE,
    }


def parse_day(value):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise argparse.ArgumentTypeError("Укажите календарную дату ГГГГ-ММ-ДД в UTC")
    try:
        return utc(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Некорректная дата UTC") from None


def options(args):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--version", action="version", version=VERSION)
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--demo",
        action="store_true",
        help="четыре архивных запуска, режим по умолчанию",
    )
    group.add_argument(
        "--demo-raw",
        action="store_true",
        help="повторить расчёт по исходным страницам TON",
    )
    group.add_argument(
        "--info", action="store_true", help="версия, параметры, даты весов в JSON"
    )
    group.add_argument(
        "--bench",
        action="store_true",
        help="локальный замер времени расчёта, нужен декодер TON",
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="проверить расчёт без сторонних зависимостей",
    )
    group.add_argument(
        "--check-raw",
        action="store_true",
        help="проверить также декодирование всех примеров",
    )
    group.add_argument(
        "--history", action="store_true", help="сверить прогнозы и исходы по датам UTC"
    )
    group.add_argument(
        "--calibration",
        action="store_true",
        help="сравнить прогнозы с частотой исходов на доступных суммах",
    )
    group.add_argument(
        "--replay",
        action="store_true",
        help="исторические оценки и исходы в формате JSONL",
    )
    group.add_argument(
        "--journal",
        type=Path,
        metavar="DIR",
        help="повторный расчёт завершённой REST-сессии TON Watch, JSONL",
    )
    group.add_argument(
        "--paper", action="store_true", help="историческая симуляция общего баланса"
    )
    group.add_argument(
        "--recent",
        action="store_true",
        help="отдельная проверка на 229 более поздних запусках",
    )
    cli.add_argument(
        "--seal",
        metavar="SHA256",
        help="независимая контрольная сумма seal.json для --journal",
    )
    group.add_argument(
        "--files",
        action="append",
        nargs=2,
        type=Path,
        metavar=("FACTORY", "PREFIX"),
        help="две локальные страницы одного запуска, можно повторить до трёх раз",
    )
    group.add_argument(
        "--batch",
        type=Path,
        metavar="FILE.jsonl",
        help="несколько запусков в формате JSONL",
    )
    group.add_argument(
        "--stdin", action="store_true", help="задания JSONL через стандартный ввод"
    )
    cli.add_argument(
        "--expect",
        action="append",
        nargs=2,
        metavar=("SHA_FACTORY", "SHA_PREFIX"),
        help="проверить SHA-256 для каждой пары --files",
    )
    cli.add_argument(
        "--since", type=parse_day, metavar="YYYY-MM-DD", help="первая дата включительно"
    )
    cli.add_argument(
        "--until",
        type=parse_day,
        metavar="YYYY-MM-DD",
        help="конечная дата исключительно",
    )
    cli.add_argument(
        "--json", action="store_true", help="JSON или одна JSON-строка на каждый запуск"
    )
    opts = cli.parse_args(args)
    if opts.seal is not None and (
        not opts.journal or not re.fullmatch("[0-9a-f]{64}", opts.seal)
    ):
        cli.error("Передайте --journal вместе с правильной контрольной суммой --seal")
    if opts.expect and (not opts.files or len(opts.expect) != len(opts.files)):
        cli.error("Передайте --expect для каждой пары --files")
    if opts.files and len(opts.files) > 3:
        cli.error("Больше трёх чтений. Для разных запусков используйте --batch")
    if opts.since is not None or opts.until is not None:
        if not (opts.history or opts.replay or opts.calibration):
            cli.error("Фильтр доступен для --history, --calibration или --replay")
        if (
            opts.since is not None
            and opts.until is not None
            and opts.since >= opts.until
        ):
            cli.error("Неверный интервал UTC")
    return opts


def _batch(opts, predict):
    root = Path.cwd()
    if opts.batch is not None:
        root = opts.batch.resolve(strict=True).parent
        core.local._need(
            stat.S_ISREG(opts.batch.lstat().st_mode),
            "Задание должно быть обычным файлом",
        )
        manager = opts.batch.open("rb")
    else:
        manager = contextlib.nullcontext(sys.stdin.buffer)
    failures = conflicts = seen = 0
    with manager as f:
        for result in batch.stream(predict, f, root):
            seen += 1
            failures += result["status"] == "invalid"
            conflicts += result["status"] == "conflict"
            data_line(result)
    core.local._need(seen > 0, "Нет заданий")
    return 2 if failures else 3 if conflicts else 0


def run(opts):
    if opts.info:
        data_line(information())
        return 0
    if opts.bench:
        import ton_final_bench as bench

        data_line(bench.run())
        return 0
    if opts.paper:
        import ton_final_balance as balance

        doc = balance.report()
        if opts.json:
            data_line(doc)
        else:
            print(*balance.human(doc), sep="\n")
        return 0
    if opts.recent:
        import ton_final_review as review

        record = review.recent()
        if opts.json:
            data_line(record)
        else:
            print(*review.description(record), sep="\n")
        return 0
    if opts.calibration:
        report = calibration.report(history.tape(), opts.since, opts.until)
        if opts.json:
            data_line(report)
        else:
            print(*calibration.human(report), sep="\n")
        return 0
    if opts.history or opts.replay:
        rows = history.tape()
        if opts.replay:
            n = 0
            for row in history.extract(rows, opts.since, opts.until):
                data_line(row)
                n += 1
            core.local._need(n > 0, "Нет прогнозов в заданном интервале")
        else:
            report = history.report(rows, opts.since, opts.until)
            if opts.json:
                data_line(report)
            else:
                print(*describe(report), sep="\n")
        return 0
    predict = load()
    if opts.check or opts.check_raw:
        info = predict.check(raw=opts.check_raw)
        info["historical_rows"] = len(history.tape())
        if opts.json:
            data_line(info)
        else:
            print(
                "Проверка пройдена. Совпали 48 прогнозов. Одна конфликтная группа пропущена."
            )
            print("Модель SHA-256", runtime.MODEL)
            if opts.check_raw:
                print("Исходные страницы TON повторно разобраны.")
        return 0
    if opts.journal:
        replies = journal.replay(opts.journal, predict, opts.seal)
        for row in replies:
            data_line(row)
        return 3 if any(x["profiles"] is None for x in replies) else 0
    if opts.batch or opts.stdin:
        return _batch(opts, predict)
    if opts.files:
        pairs = [
            (*paths, opts.expect[i] if opts.expect else None)
            for i, paths in enumerate(opts.files)
        ]
        result = [predict(pairs)]
    else:
        result = predict.demo(raw=opts.demo_raw)
    if opts.json:
        for row in result:
            data_line(row)
    else:
        print(
            VERSION,
            "· Uranus v3.1 ·",
            "локальные данные" if opts.files else "архивные примеры",
        )
        print("Наблюдаем первые 15 с. Условный вход на +20 с и выход на +80 с.")
        for row in result:
            print()
            print(*human(row), sep="\n")
        print(
            "\n«При задержках» — рост ≥20% во всех 36 сочетаниях задержек от 5 до 10 с."
        )
        print("Вероятности условны. Реальные заявки не отправляются.")
    return 3 if opts.files and result[0]["status"] == "conflict" else 0


def main(args=None):
    opts = options(args)
    try:
        return run(opts)
    except Reject as e:
        reason = str(e)
    except (
        ValueError,
        KeyError,
        OSError,
        TypeError,
        RuntimeError,
        ImportError,
        ArithmeticError,
        IndexError,
    ):
        reason = "Не удалось проверить комплект, данные или параметры. Проверьте SHA-256 и формат файлов."
    if opts.json or opts.stdin or opts.batch or opts.replay or opts.journal:
        print(
            encode(
                {
                    "status": "invalid",
                    "error": reason,
                    "execution_allowed": False,
                    "profiles": None,
                }
            )
            .decode()
            .strip(),
            file=sys.stderr,
        )
    else:
        print("Ошибка.", reason, file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
