"""TON V2. Локальная модель для первых 15 секунд запуска Uranus v3.1."""

from __future__ import annotations

import argparse
import contextlib
import os
import stat
import sys
from pathlib import Path

from tonml.core import encode

from . import api, console, journal, release


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    x = p.add_mutually_exclusive_group()
    for name, help0 in (
        ("demo", "Примеры без дополнительных библиотек"),
        ("demo-raw", "Перечитать исходные страницы и показать затраты времени"),
        ("check", "Проверка весов, формул и эталонных ответов"),
        ("check-raw", "Дополнительно сверить исходные транзакции"),
        ("tour", "Короткая демонстрация MVP без интернета"),
        ("backtest", "Пересчитать 30 937 сценариев с весами своего периода"),
        ("history", "Исторические примеры положительного и отрицательного исхода"),
        ("paper", "Полный учебный журнал симуляции"),
        (
            "reliability",
            "Сравнить вероятности риска и оценки ROI с частотами по группам",
        ),
        ("report", "Метрики, контрольные окна и пропущенные возможности"),
        ("bench", "Измерить задержку на этой машине, включая чтение файлов"),
        ("stdin", "JSONL из стандартного ввода, один запуск на строку"),
    ):
        x.add_argument("--" + name, action="store_true", help=help0)
    x.add_argument(
        "--files",
        nargs=2,
        action="append",
        metavar=("FACTORY", "PREFIX"),
        type=Path,
        help="Одна пара исходных файлов, до трёх чтений",
    )
    x.add_argument(
        "--case", type=int, help="Номер исторической попытки из симуляции, от 1 до 26"
    )
    x.add_argument(
        "--replay",
        nargs="?",
        const="later",
        metavar="WINDOW",
        help="Рассчитать по исходным страницам проверочное окно, по умолчанию later",
    )
    x.add_argument("--batch", type=Path, help="Задания из локального JSONL")
    x.add_argument("--inspect", type=Path, help="Проверить и свести журнал --log")
    p.add_argument(
        "--against",
        metavar="WINDOW",
        help="При --inspect сопоставить весь журнал с исходами встроенного окна",
    )
    p.add_argument("--receipt", help="Проверить финальную сумму журнала при --inspect")
    p.add_argument(
        "--expect",
        nargs=2,
        action="append",
        metavar=("SHA_FACTORY", "SHA_PREFIX"),
        help="Одна пара SHA-256 на каждое --files",
    )
    p.add_argument("--log", type=Path, help="Новый проверяемый журнал прогнозов")
    p.add_argument("--explain", action="store_true", help="Показать вклады факторов")
    p.add_argument("--json", action="store_true", help="Машиночитаемый вывод")
    p.add_argument(
        "--repeat",
        type=int,
        default=None,
        help="Повторы для --bench и --replay, от 1 до 1000",
    )
    return p


def settings(argv):
    p = parser()
    if not (sys.argv[1:] if argv is None else argv):
        argv = ["--tour"]
    a = p.parse_args(argv)
    if a.case is not None and not 1 <= a.case <= 26:
        p.error("Попытки пронумерованы от 1 до 26.")
    if a.against is not None and not a.inspect:
        p.error("--against применяется вместе с --inspect.")
    if a.replay is not None or a.against is not None:
        from .evidence_pins import SAMPLE_PINS

        if (a.replay if a.replay is not None else a.against) not in SAMPLE_PINS:
            p.error("Доступные окна " + ", ".join(SAMPLE_PINS))
    if a.expect and len(a.expect) != len(a.files or []):
        p.error("Число --expect должно равняться числу --files.")
    if a.files and len(a.files) > 3:
        p.error("До трёх чтений на один запуск.")
    if a.repeat is not None and (
        not (a.bench or a.replay) or not 1 <= a.repeat <= 1000
    ):
        p.error("--repeat от 1 до 1000 предназначен для --bench и --replay.")
    if a.receipt is not None and (
        not a.inspect
        or len(a.receipt) != 64
        or any(c not in "0123456789abcdef" for c in a.receipt)
    ):
        p.error("--receipt требует 64 знака SHA-256 и --inspect.")
    if a.log and (
        a.check
        or a.tour
        or a.backtest
        or a.case
        or a.check_raw
        or a.inspect
        or a.report
        or a.reliability
        or a.paper
        or a.history
        or a.bench
    ):
        p.error("--log сохраняет только прогнозы.")
    return a


def output(doc):
    sys.stdout.buffer.write(encode(doc))
    sys.stdout.buffer.flush()


def predictions(a):
    if a.batch or a.stdin or a.files or a.demo_raw:
        model = api.load()
        if a.batch or a.stdin:
            if a.batch:
                path = a.batch.absolute()
                if path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
                    raise ValueError("Invalid input file")
                with path.open("rb") as src:
                    yield from model.stream(src, path.parent)
            else:
                yield from model.stream(sys.stdin.buffer)
        elif a.files:
            args = [
                (*pair, a.expect[i] if a.expect else None)
                for i, pair in enumerate(a.files)
            ]
            yield journal.message(model(args))
        else:
            for pairs in release.rt.example_pairs():
                yield journal.message(model(pairs))
    else:
        for row in release.load().demo():
            yield journal.message(row)


def process(a):
    if a.reliability:
        from . import reliability

        report = reliability.report()
        if a.json:
            output(report)
        else:
            print(*reliability.human(report), sep="\n")
        return 0
    if a.replay:
        from . import replay
        from .evidence_pins import SAMPLE_PINS

        report = replay.verify(
            a.replay, SAMPLE_PINS[a.replay], repeat=a.repeat or 1, log_path=a.log
        )
        if report.get("receipt"):
            print("SHA-256", report["receipt"], file=sys.stderr)
        if a.json:
            output(report)
        else:
            print(*replay.human(report), sep="\n")
        return 0 if report["latency"]["p99_ms"] <= release.k.BUDGET_MS else 4
    if a.case or a.backtest or a.tour:
        from . import evidence, history

        if a.backtest:
            report = history.checked()
            if a.json:
                output(report)
            else:
                print(
                    f"По 154 срезам пересчитано {report['profiles']} сценариев. Все итоги совпали."
                )
                print(
                    f"Допущено после начального периода {report['eligible']}. Отмечено {report['offers']}, в плюсе {report['positive']}."
                )
                print(
                    f"После проверки капитала и лимита на создателя сделано {len(report['ledger'])} попыток до остановки."
                )
                print(
                    f"MSE оценки ROI {report['metrics']['roi']:.6f}. Brier риска {report['metrics']['risk']:.6f}."
                )
        else:
            card = evidence.card()
            case = history.selected([card["ledger"][(a.case or 1) - 1]])[0]
            if a.tour:
                latest = release.load().demo()[0]
                if a.json:
                    output(
                        {
                            "historical": case,
                            "demo": latest,
                            "development": card["development"],
                            "execution_allowed": False,
                        }
                    )
                else:
                    print("TON V2   •   первые 15 секунд   •   только моделирование\n")
                    print(*history.present(case, explain=a.explain), sep="\n")
                    print("\nТе же четыре суммы на другом запуске с итоговыми весами")
                    print(*console.human(latest, a.explain), sep="\n")
                    print()
                    print(*console.legend(), sep="\n")
                    print(
                        "\nПодробности доступны через --report, --history, --case 26 и --replay."
                    )
            elif a.json:
                output(case)
            else:
                print(*history.present(case, explain=a.explain), sep="\n")
        return 0
    if a.inspect:
        if a.against:
            from . import replay
            from .evidence_pins import SAMPLE_PINS

            output(
                replay.against(a.inspect, a.receipt, a.against, SAMPLE_PINS[a.against])
            )
        else:
            output(journal.inspect(a.inspect, a.receipt))
        return 0
    if a.bench:
        from . import latency

        report = latency.local(a.repeat or 30)
        if a.json:
            output(report)
        else:
            print(*latency.describe(report), sep="\n")
        return 0 if report["warm_p99_within_budget"] else 4
    if a.check or a.check_raw:
        from . import evidence

        report = evidence.accept(raw=a.check_raw)
        if a.json:
            output(report)
        else:
            print("Проверка пройдена.", report["v2_issued_utc"])
            print(
                f"Профилей V2 {report['v2_amounts_checked']}, конфликтов подавлено {report['conflicts_suppressed']}, строк журнала {report['paper_rows']}."
            )
            print(
                f"Проверены исходные страницы во встроенных окнах, всего {report['sample_pages_checked']}."
                if a.check_raw
                else "Для проверки исходных страниц используйте --check-raw."
            )
            from tonml.core import iso

            for tag, step in report["archive_receipts"].items():
                right = iso(step["outcome_transfer"]["start_ns"] // 10**9)
                left = iso(step["forecasts_ns"] // 10**9)
                print(
                    f"{tag}   Запусков {step['n']}. Прогнозы записаны {left}, запрос исходов начался {right}."
                )
            print("SHA-256", report["v2_sha256"])
        return 0
    if a.report or a.paper or a.history:
        from . import evidence

        card = evidence.card()
        if not a.report:
            from . import history

            history.selected(card["ledger" if a.paper else "examples"])
        if a.report:
            if a.json:
                output(card)
            else:
                print(*console.overview(card), sep="\n")
        elif a.json:
            for r in card["ledger" if a.paper else "examples"]:
                output({"kind": "oof_simulation", "execution_allowed": False, **r})
        else:
            print(*console.timeline(card, all_rows=a.paper), sep="\n")
        return 0
    errors = 0
    suppressed = False
    stream = a.json or a.batch or a.stdin
    with journal.Journal(a.log) if a.log else contextlib.nullcontext() as writer:
        if not stream:
            print("TON V2   •   Uranus v3.1   •   первые 15 секунд   •   без сделок")
            print()
        for row in predictions(a):
            if writer:
                writer.add(row)
            if stream:
                output(row)
            else:
                print(*console.human(row, a.explain), sep="\n", flush=True)
                print()
            if row["status"] == "invalid":
                errors += 1
            if row["status"] == "conflict" or row.get("over_budget"):
                suppressed = True
        if not stream:
            print(*console.legend(), sep="\n")
    if writer:
        print("Контрольная сумма журнала", writer.footer, file=sys.stderr)
    if errors:
        return 2
    if (a.files or a.batch or a.stdin) and suppressed:
        return 3
    return 0


def main(argv=None):
    try:
        return process(settings(argv))
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        try:
            with open(os.devnull, "wb") as null:
                os.dup2(null.fileno(), sys.stdout.fileno())
        except OSError:
            pass
        return 1
    except FileExistsError:
        print("Файл журнала уже существует. Выберите новое имя.", file=sys.stderr)
    except release.Reject as exc:
        print("Вход отклонён.", exc, file=sys.stderr)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        ImportError,
        IndexError,
        ArithmeticError,
        RuntimeError,
    ):
        print(
            "Проверка не пройдена. Проверьте версию комплекта, файлы и параметры запуска.",
            file=sys.stderr,
        )
    return 2
