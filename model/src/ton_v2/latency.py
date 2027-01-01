"""CPU wall clock measurements for this installation. Keep imports and cold load separate."""

from __future__ import annotations

import platform
from time import perf_counter_ns

from tonml.core import require

from . import api, journal, release


def local(repeat=30):
    require(type(repeat) is int and 1 <= repeat <= 1000, "Benchmark rounds")
    groups = release.rt.example_pairs()
    start = perf_counter_ns()
    session = api.load()
    setup = (perf_counter_ns() - start) / 1e6
    cold = session([groups[0][0]])["local_inference_ns"]
    expected = release.load().demo()
    single = []
    triple = []
    for i, group in enumerate(groups):
        triple.append((group, expected[i]["status"]))
        for pair in group:
            single.append(([pair], "observed"))
    results = {}
    for key, jobs in (("one_pair", single), ("three_pairs", triple)):
        timings = []
        for turn in range(repeat + 1):
            for readings, status in jobs:
                data = session(readings)
                require(
                    data["status"] == status
                    and data["matched_expected_sha256"]
                    and (data["profiles"] is None) == (status == "conflict")
                    and not data["execution_allowed"],
                    "Benchmark mismatch",
                )
                if turn:
                    timings.append(data["local_inference_ns"])
        results[key] = {**journal.summary_ms(timings), "jobs": len(jobs)}
    return {
        "schema": "ton-v2-local-cpu-1",
        "model": release.BUNDLE,
        "architecture": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "clock": "perf_counter_ns",
        "budget_ms": release.k.BUDGET_MS,
        "network": False,
        "execution_allowed": False,
        "includes": "file read, digest, TON decoding, validation, all four amounts, policy",
        "excludes": "interpreter and module import, acquisition, JSONL envelope and logging",
        "initialization_ms": setup,
        "first_call_ms": cold / 1e6,
        "resident": results,
        "warm_p99_within_budget": all(
            x["p99_ms"] <= release.k.BUDGET_MS for x in results.values()
        ),
    }


def describe(report):
    yield f"Подготовка {report['initialization_ms']:.2f} мс, первый вызов {report['first_call_ms']:.2f} мс."
    yield "Прогретая модель, миллисекунды. Один запуск содержит четыре суммы."
    yield "  Чтения    вызовов       p50       p95       p99      макс.   свыше 40"
    for key, n in (("one_pair", 1), ("three_pairs", 3)):
        s = report["resident"][key]
        yield f"{n:8d}{s['n']:11d}{s['p50_ms']:10.2f}{s['p95_ms']:10.2f}{s['p99_ms']:10.2f}{s['max_ms']:10.2f}{s['over_budget']:11d}"
    yield "Сеть, запуск Python, разбор внешнего задания и запись лога в замер не входят."
    yield (
        "Бюджет p99 выполнен."
        if report["warm_p99_within_budget"]
        else "Бюджет p99 превышен."
    )
