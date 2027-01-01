"""One resident API. Replay two built-in raw pairs without waiting or trading."""

from __future__ import annotations

import platform
from collections import Counter
from time import perf_counter_ns

from ton_v2 import journal, release
from tonml.core import digest, read, require

from . import exhibit_pin, exhibit_source, second
from .local_api import Session


def fixtures():
    f, p, pins = release.rt.example_pairs()[1][0]
    factory, master = f.read_bytes(), p.read_bytes()
    require(tuple(pins) == (digest(f), digest(p)), "Demo pair changed")
    samples = [
        (1798630998, age, factory, master, tuple(pins), None) for age in (15, 80)
    ]
    path = exhibit_source.OUT
    doc = read(path / "input.json", exhibit_pin.INPUT)
    pages = {key: path / (key + ".bin") for key in ("factory", "first", "second")}
    require(
        all(digest(v) == doc["pages"][k] for k, v in pages.items()),
        "MVP example changed",
    )
    for age, k in ((15, "first"), (80, "second")):
        samples.append(
            (
                doc["t0"],
                age,
                pages["factory"].read_bytes(),
                pages[k].read_bytes(),
                (doc["pages"]["factory"], doc["pages"][k]),
                doc["token_sha256"],
            )
        )
    return samples


def sample(model, cases, repeats, *, clock=perf_counter_ns):
    history = {15: [], 80: []}
    errors = {15: Counter(), 80: Counter()}
    keys = {}
    reference = {}
    warm = []
    over = {15: 0, 80: 0}
    for run in range(repeats + 1):
        for t, age, factory, master, pins, token in cases:
            expected = token or keys.get(t)
            start = clock()
            answer = model.forecast(
                factory,
                master,
                age=age,
                covered_until_utc_exclusive=t + age,
                expected_pages=pins,
                expected_token_sha256=expected,
            )
            elapsed = clock() - start
            require(
                elapsed >= 0
                and not (answer.trading_signal or answer.execution_allowed),
                "Non-research response",
            )
            if run:
                history[age].append(elapsed)
            else:
                warm.append(
                    {
                        "age": age,
                        "ms": elapsed / 1e6,
                        "available": answer.available,
                        "reason": answer.reason,
                        "over_budget": elapsed > second.LIMIT,
                    }
                )
            if not answer.available:
                require(
                    answer.reason == "local_timeout",
                    "Example rejected for another reason",
                )
                if run:
                    errors[age][answer.reason] += 1
                continue
            if run and elapsed > second.LIMIT:
                over[age] += 1
            require(
                answer.activation_utc == t
                and answer.token_sha256 == keys.setdefault(t, answer.token_sha256)
                and (expected is None or expected == answer.token_sha256)
                and len(answer.profiles) == 4,
                "Unexpected deployment or size",
            )
            # No caching or serialization inside the timer. Confirm that every
            # repeated result equals the first successful result for that pair.
            require(reference.setdefault((t, age), answer) == answer, "Forecast drift")
    rows = {}
    for age in (15, 80):
        rec = journal.summary_ms(history[age])
        rec.update(
            timeouts=errors[age]["local_timeout"],
            available_after_budget=over[age],
            valid_in_budget=rec["n"] - over[age] - errors[age]["local_timeout"],
        )
        rows[str(age)] = rec
    return warm, rows


def run(repeats):
    require(type(repeats) is int and 1 <= repeats <= 200, "Use 1 to 200 repetitions")
    cases = fixtures()
    start = perf_counter_ns()
    model = Session()
    load = perf_counter_ns() - start
    warm, groups = sample(model, cases, repeats)
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "load_ms": load / 1e6,
        "warmup": warm,
        "groups": groups,
        "distinct_launches": len({t for t, *_ in cases}),
        "repetitions": repeats,
        "limit_ms": second.LIMIT / 1e6,
        "all_in_budget": all(x["valid_in_budget"] == x["n"] for x in groups.values()),
        "timed": "Session.forecast on in-memory raw pages, including parsing. No file reads, network, startup or JSON output.",
        "execution_allowed": False,
        "trading_signal": False,
        "live_validated": False,
        "network_requests": 0,
    }


def describe(q):
    yield f"Одна сессия Python {q['python']} · {q['machine']} · загрузка моделей {q['load_ms']:.1f} мс."
    yield f"Разогрев · вызовов {len(q['warmup'])}, самый долгий занял {max(v['ms'] for v in q['warmup']):.2f} мс."
    for age, row in q["groups"].items():
        yield f"+{age} с · в пределах 40 мс {row['valid_in_budget']}/{row['n']} · p50 {row['p50_ms']:.2f} · p95 {row['p95_ms']:.2f} · p99 {row['p99_ms']:.2f} · максимум {row['max_ms']:.2f} мс."
        if row["valid_in_budget"] != row["n"]:
            yield f"  Отказов по времени {row['timeouts']}, опозданий по внешнему таймеру при наличии ответа {row['available_after_budget']}."
    yield "Два архивных токена, все четыре суммы. Задержка измерена от передачи байтов до возврата объекта."
    yield "Сеть, чтение файлов и печать исключены. Повторы на двух примерах не гарантируют скорость на других токенах."
