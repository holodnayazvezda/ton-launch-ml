"""Concurrent downloads, one SQLite writer and one shared retry gate per process."""

from __future__ import annotations

import shutil
import sqlite3
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path
from threading import Event

from . import store
from .pages import MAX_WIRE, following
from .plan import ArchiveError, Plan, require

KEY_EXIT = 3
LIMIT_EXIT = 4
FREE_SPACE = 256_000_000


def _space(path, active, charged, limit):
    reserve = (active + 1) * (MAX_WIRE + 262144) + store.GUARD
    return (
        charged + MAX_WIRE <= limit
        and path.stat().st_size + reserve <= limit
        and shutil.disk_usage(path.parent).free > FREE_SPACE + reserve
    )


def _delay(status, failures, requested):
    return max(15 if status == 429 else 0, min(120, 2 ** min(failures, 7)), requested)


def _queue(con, jobs):
    todo = store.verify(con, jobs)
    charged, retry, failures, probe = con.execute(
        "SELECT wire,retry_at,failures,probe FROM meta WHERE id=1"
    ).fetchone()
    if probe:
        pending = next((w for w in todo if w.job.account == probe), None)
        require(pending is not None, "Ошибка очереди повтора.")
        todo.remove(pending)
        todo.appendleft(pending)
    return todo, charged, retry, failures, probe


def run(
    plan: Plan,
    shard: int,
    path: Path,
    clients,
    stop: Event,
    *,
    source="toncenter",
    log=print,
    now=time.time,
    monotonic=time.monotonic,
):
    jobs = plan.part(shard)
    require(len(clients) == plan.threads, "Для каждого потока нужен один клиент.")
    free = deque(range(plan.threads))
    next_start = {number: 0.0 for number, _ in clients}
    if source == "toncenter":
        require(
            max(job.end for job in jobs) <= now(),
            "Окно ещё не завершено. Дождитесь его конца.",
        )
    limit = plan.limit_mib * 2**20
    with store.lock(path), closing(sqlite3.connect(path)) as con:
        con.execute("PRAGMA trusted_schema=OFF")
        if con.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]:
            require(
                store.identity(con, plan)[:2] == (shard, source),
                "Другая часть или режим архива.",
            )
        store.init(con, plan, shard, source)
        todo, charged, retry, failures, probe = _queue(con, jobs)
        done = len(jobs) - len(todo)
        log(
            f"Часть {shard}/{plan.shards} · готово {done}/{len(jobs)} · потоков {plan.threads}"
        )
        active = {}
        code = 0
        if source == "toncenter":
            log(
                f"Ключей {len(next_start)} · до {plan.requests_per_second:g} запросов/с на ключ"
            )
        last_log = monotonic()
        completed_pages = 0
        if probe:
            log(f"Пауза перед повтором {max(0, retry - now()):.1f} с.")
        with ThreadPoolExecutor(max_workers=plan.threads) as pool:
            while todo or active:
                for future in list(active):
                    if not future.done():
                        continue
                    work, slot = active.pop(future)
                    free.append(slot)
                    number = clients[slot][0]
                    try:
                        reply = future.result()
                    except ArchiveError as exc:
                        log(str(exc))
                        stop.set()
                        code = code or 2
                        continue
                    # A reservation survives crashes, conservatively charging unfinished GETs.
                    charged += reply.wire - MAX_WIRE
                    with con:
                        con.execute("UPDATE meta SET wire=?", (charged,))
                        if reply.status in (401, 403):
                            stop.set()
                            if code != KEY_EXIT:
                                for _ in range(3):
                                    log(
                                        f"ОШИБКА TONCENTER_API_KEY №{number} (HTTP {reply.status}). СБОР ОСТАНОВЛЕН."
                                    )
                            code = KEY_EXIT
                        elif reply.status == 200 and reply.data is not None:
                            completed_pages += 1
                            data = reply.data
                            store.save(con, work, data)
                            nxt = following(work, data.count, data.last)
                            if nxt:
                                todo.append(nxt)
                            else:
                                done += 1
                            if probe == work.job.account:
                                probe, failures, retry = None, 0, 0
                                con.execute(
                                    "UPDATE meta SET probe=NULL,failures=0,retry_at=0"
                                )
                                log("Соединение восстановлено.")
                        elif (
                            reply.status in (0, 408, 425, 429)
                            or 500 <= reply.status < 600
                        ):
                            if probe is None or probe == work.job.account:
                                probe = work.job.account
                                failures += 1
                                todo.appendleft(work)
                            else:
                                todo.append(work)
                            retry = max(
                                retry,
                                now() + _delay(reply.status, failures, reply.wait),
                            )
                            con.execute(
                                "UPDATE meta SET probe=?,failures=?,retry_at=?",
                                (probe, failures, retry),
                            )
                            cause = (
                                f"HTTP {reply.status}" if reply.status else "Сбой сети"
                            )
                            log(
                                f"{cause}. Пауза {retry - now():.1f} с, затем один пробный запрос."
                            )
                        else:
                            stop.set()
                            code = code or 2
                            log(
                                f"Ответ отклонён (HTTP {reply.status}). Позиция сохранена."
                            )
                if stop.is_set() and not active:
                    break
                if monotonic() - last_log >= 30:
                    rate = completed_pages / (monotonic() - last_log)
                    log(
                        f"Готово {done}/{len(jobs)} · {rate:.2f} стр./с · учтено с резервом {charged:,} байт"
                    )
                    completed_pages = 0
                    last_log = monotonic()
                eligible = (
                    not stop.is_set()
                    and todo
                    and len(active) < plan.threads
                    and (not probe or (not active and now() >= retry))
                )
                if eligible:
                    # One slot per connection. Workers sharing a key share its clock, too.
                    slot = min(free, key=lambda i: next_start[clients[i][0]])
                    number, request = clients[slot]
                    ready = next_start[number]
                if eligible and monotonic() >= ready:
                    if _space(path, len(active), charged, limit):
                        work = todo.popleft()
                        with con:
                            charged += MAX_WIRE
                            con.execute("UPDATE meta SET wire=?", (charged,))
                        free.remove(slot)
                        active[pool.submit(request, work)] = (work, slot)
                        next_start[number] = monotonic() + 1 / plan.requests_per_second
                        continue
                    if not active:
                        log("Лимит данных или свободного места. Прогресс сохранён.")
                        return LIMIT_EXIT
                interval = (
                    min(0.25, max(0.001, ready - monotonic())) if eligible else 0.25
                )
                if active:
                    wait(active, timeout=interval, return_when=FIRST_COMPLETED)
                elif todo and not stop.is_set():
                    stop.wait(interval)
        log(f"Готово {done}/{len(jobs)} · архив {path}")
        return code or (130 if stop.is_set() and done < len(jobs) else 0)
