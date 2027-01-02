"""Concurrent downloads, one SQLite writer and one shared retry gate per process."""

from __future__ import annotations

import shutil
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from . import store
from .pages import MAX_WIRE, Work, following
from .plan import ArchiveError, Plan, require
from .transport import Response

KEY_EXIT = 3
LIMIT_EXIT = 4
FREE_SPACE = 256_000_000
PAGE_OVERHEAD = 256 * 1024
LOG_INTERVAL = 30


def _space(path, active, charged, limit):
    reserve = (active + 1) * (MAX_WIRE + PAGE_OVERHEAD) + store.GUARD
    return (
        charged + MAX_WIRE <= limit
        and path.stat().st_size + reserve <= limit
        and shutil.disk_usage(path.parent).free > FREE_SPACE + reserve
    )


@dataclass
class RetryGate:
    """Pause all connections until one saved request succeeds."""

    until: float
    failures: int
    probe: str | None

    def permits(self, active, now):
        return not self.probe or (not active and now() >= self.until)

    def postpone(self, todo: deque[Work], work: Work, reply: Response, now: float):
        if self.probe is None or self.probe == work.job.account:
            self.probe = work.job.account
            self.failures += 1
            todo.appendleft(work)
        else:
            todo.append(work)
        backoff = min(120, 2 ** min(self.failures, 7))
        delay = max(backoff, reply.wait, 15 if reply.status == 429 else 0)
        self.until = max(self.until, now + delay)

    def persist(self, con):
        con.execute(
            "UPDATE meta SET probe=?, failures=?, retry_at=?",
            (self.probe, self.failures, self.until),
        )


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
    return todo, charged, RetryGate(retry, failures, probe)


def _save_page(con, todo, gate, work, data, log) -> bool:
    """Return whether the address is complete, including an empty final page."""
    store.save(con, work, data)
    next_page = following(work, data.count, data.last)
    if next_page:
        todo.append(next_page)
    if gate.probe == work.job.account:
        gate.probe, gate.failures, gate.until = None, 0, 0
        gate.persist(con)
        log("Соединение восстановлено.")
    return next_page is None


def _stop_on_error(status, number, stop, code, log):
    stop.set()
    if status in (401, 403):
        if code != KEY_EXIT:
            for _ in range(3):
                log(f"ОШИБКА TONCENTER_API_KEY №{number} (HTTP {status}). СБОР ОСТАНОВЛЕН.")
        return KEY_EXIT
    log(f"Ответ отклонён (HTTP {status}). Позиция сохранена.")
    return code or 2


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
    with store.writer(path, plan, shard, source) as con:
        todo, charged, gate = _queue(con, jobs)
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
        if gate.probe:
            log(f"Пауза перед повтором {max(0, gate.until - now()):.1f} с.")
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
                        if reply.status == 200 and reply.data is not None:
                            completed_pages += 1
                            done += _save_page(con, todo, gate, work, reply.data, log)
                        elif reply.retryable:
                            gate.postpone(todo, work, reply, now())
                            gate.persist(con)
                            cause = f"HTTP {reply.status}" if reply.status else "Сбой сети"
                            log(f"{cause}. Пауза {gate.until - now():.1f} с, затем один пробный запрос.")
                        else:
                            code = _stop_on_error(reply.status, number, stop, code, log)
                if stop.is_set() and not active:
                    break
                if monotonic() - last_log >= LOG_INTERVAL:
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
                    and gate.permits(active, now)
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
