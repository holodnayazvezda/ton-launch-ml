"""Decode a verified Uranus Factory archive into one time window per token, offline."""

from __future__ import annotations

import csv

from . import store
from .pages import unpack
from .plan import load, require, utc


def roster(config, db, output, seconds):
    from model.engine.chain.factory import FACTORY, decode

    require(
        0 < seconds <= 2**32 - 1, "Интервал должен быть положительным числом секунд."
    )
    plan = load(config)
    with store.reader(db) as con:
        shard, _, _ = store.identity(con, plan)
        jobs = plan.part(shard) if shard else plan.jobs
        factory = next((job for job in jobs if job.account == FACTORY), None)
        require(factory, "В плане нет Uranus Factory.")
        launches = {}

        def scan(work, page):
            if work.job != factory or not page.count:
                return
            rows, found = decode(unpack(page.payload), factory.start, factory.end)
            require(len(rows) == page.count, "Не совпала длина страницы.")
            for account, (launch, _) in found.items():
                require(account not in launches, "Повтор адреса в развёртываниях.")
                launches[account] = launch["factory_tx"]["chain_utc"]

        pending = store.verify(con, jobs, scan)
        require(all(w.job != factory for w in pending), "Сбор Factory ещё не завершён.")
    require(launches, "В этом окне нет подтверждённых развёртываний Uranus v3.1.")
    result = []
    for account, stamp in sorted(launches.items(), key=lambda item: (item[1], item[0])):
        require(stamp + seconds < 2**32, "Окно вне допустимого диапазона TON.")
        result.append((account, utc(stamp), utc(stamp + seconds)))
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["account", "start_utc", "end_utc"])
        writer.writerows(result)
    return len(result)
