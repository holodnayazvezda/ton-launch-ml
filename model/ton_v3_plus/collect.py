"""Nine fixed workers for one deduplicated Uranus wallet roster. Read only.

Feed one secret per line on a non-echoing local terminal. Credentials exist
only in process memory, never in URLs, receipts or the command line.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import http.client
import json
import os
import re
import resource
import shutil
import signal
import sqlite3
import ssl
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from urllib.parse import urlencode

import ton_ml_indexed as idx
from tonml.core import encode, require
from tonml.public_reader import exclusive_reader

from .sources import BASE, COUNT, WORKERS, check_write, plan

DB = BASE / "receipts.sqlite3"
PIN = "9dc1dc636380f638ba85af8a849e1612f3eddbfa3c7d8693cbd97bef5e79e020"
MAX_RAW = 8_000_000
MAX_WIRE = 3_000_000
MAX_DB = 512_000_000
SPACE_FLOOR = 8_000_000_000
MIN_GAP = 0.125
HOST = "toncenter.com"


def emit(*values):
    print(datetime.now(UTC).strftime("%H:%M:%S"), *values, flush=True)


def path(job):
    if job.get("route"):
        require(
            job["route"].startswith("/api/v3/transactions?")
            and len(job["route"]) < 512
            and all(c.isascii() and 32 < ord(c) < 127 for c in job["route"]),
            "Bad request",
        )
        return job["route"]
    return "/api/v3/transactions?" + urlencode(
        {
            "account": job["wallet"],
            "end_utime": job["first"] - 1,
            "sort": "asc",
            "limit": COUNT,
            "offset": 0,
        }
    )


def decoded(body, compressed):
    if compressed:
        stream = zlib.decompressobj(zlib.MAX_WBITS + 16)
        raw = stream.decompress(body, MAX_RAW + 1)
        require(
            stream.eof and not stream.unused_data and not stream.unconsumed_tail,
            "Invalid gzip page",
        )
    else:
        raw = body
    require(0 < len(raw) <= MAX_RAW, "Oversized raw page")
    return raw


def verify(job, raw):
    values = idx.decode(raw)["transactions"]
    require(isinstance(values, list) and len(values) <= COUNT, "Transaction limit")
    # A provider may omit an intermediate operation or return a recreated
    # account. Quarantine evidence with any broken link. No partial sequence
    # or unverified account history may enter the feature store.
    for row in values:
        idx.chain([row], job["wallet"])
        require(0 < row["now"] < job["first"], "Future transaction")
    try:
        txs = idx.chain(values, job["wallet"])
    except ValueError as exc:
        if str(exc).startswith(
            ("Broken transaction predecessor", "Broken account-state chain")
        ):
            return "broken_chain", []
        raise
    require(
        txs == values and all(0 < x["now"] < job["first"] for x in txs),
        "Wrong sorting or future transaction",
    )
    if not txs:
        return "absent", txs
    first = txs[0]
    if (
        idx.number(first["prev_trans_lt"]) != 0
        or idx.hexhash(first["prev_trans_hash"]) != "00" * 32
    ):
        return "left_censored", txs
    return "verified", txs


def connection(database=DB):
    db = sqlite3.connect(database, timeout=30)
    db.execute("pragma trusted_schema=OFF")
    db.execute("pragma busy_timeout=30000")
    return db


def setup(database=DB):
    require(database.resolve() == database, "Indirect receipt DB")
    with contextlib.closing(connection(database)) as db, db:
        db.execute("pragma journal_mode=WAL")
        db.execute("pragma synchronous=FULL")
        db.execute("""create table if not exists pages(
            id text primary key, lane integer not null, cutoff integer not null,
            started integer not null, finished integer not null, category text not null,
            n integer not null, sha text not null, packed blob not null, wire integer not null)""")
        db.execute("""create table if not exists attempts(
            id text, lane integer, start_ns integer, end_ns integer, status text, delay real)""")
        return {r[0] for r in db.execute("select id from pages")}


class Shared:
    def __init__(self, total, done, seconds):
        self.lock = threading.Lock()
        self.next = 0.0
        self.gap = MIN_GAP
        self.stop = threading.Event()
        self.deadline = time.monotonic() + seconds
        self.total = total
        self.done = done
        self.initial = done
        self.success = set()
        self.start = time.monotonic()
        self.failure = None
        self.streak = 0

    def cancel(self, why):
        with self.lock:
            if not self.failure:
                emit("Остановка", why)
                self.failure = why
            self.stop.set()

    def throttle(self):
        while not self.stop.is_set():
            now = time.monotonic()
            if now >= self.deadline:
                self.cancel("Закончился интервал сбора")
                return False
            with self.lock:
                remaining = self.next - now
                if remaining <= 0:
                    self.next = now + self.gap
                    return True
            self.stop.wait(min(remaining, 1.0))
        return False

    def pause(self, seconds, rate_limited):
        with self.lock:
            self.next = max(self.next, time.monotonic() + seconds)
            if rate_limited:
                self.gap = min(2.0, self.gap * 1.6)
                self.streak = 0

    def progress(self, lane):
        with self.lock:
            self.done += 1
            self.streak += 1
            if self.streak >= 120:
                self.gap = max(MIN_GAP, self.gap / 1.1)
                self.streak = 0
            first = lane not in self.success
            self.success.add(lane)
            if first:
                emit(f"Поток {lane} • первая страница проверена")
            if first or self.done % 100 == 0 or self.done == self.total:
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                if sys.platform != "darwin":
                    rss *= 1024
                used = sum(
                    p.stat().st_size
                    for p in self.database.parent.glob(self.database.name + "*")
                    if p.is_file()
                )
                rate = (self.done - self.initial) / max(
                    0.001, time.monotonic() - self.start
                )
                if not first or self.done == self.total:
                    emit(
                        f"Готово {self.done}/{self.total} • {rate:.2f} адресов/с • пик процесса {rss // 10**6} МБ • диск {used // 10**6} МБ"
                    )
                if (
                    rss > 1_250_000_000
                    or used >= MAX_DB
                    or shutil.disk_usage(self.database.parent).free < SPACE_FLOOR
                ):
                    self.failure = "Лимит памяти или диска"
                    self.stop.set()


class Reader:
    def __init__(self):
        self.context = ssl.create_default_context()
        self.conn = None

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def page(self, job, token):
        if self.conn is None:
            self.conn = http.client.HTTPSConnection(
                HOST, timeout=18, context=self.context
            )
        self.conn.request(
            "GET",
            path(job),
            headers={
                "X-API-Key": token,
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "User-Agent": "TON-Uranus-Archive/1.0",
            },
        )
        reply = self.conn.getresponse()
        if reply.status != 200:
            self.close()
            return (
                reply.status,
                idx.retry_seconds(reply.getheader("Retry-After")),
                None,
                None,
            )
        require(reply.headers.get_content_type() == "application/json", "Wrong type")
        coding = reply.getheader("Content-Encoding", "identity").lower()
        require(coding in ("identity", "gzip"), "Unknown encoding")
        body = reply.read(MAX_WIRE + 1)
        require(0 < len(body) <= MAX_WIRE, "Invalid body size")
        raw = decoded(body, coding == "gzip")
        require(token.encode() not in raw, "Reflected credentials")
        return 200, 0, raw, len(body)


def take(shared, reader, db, lane, token, job):
    attempts = 0
    require(lane == job["lane"], "Incorrect assignment")
    while shared.throttle():
        start = time.time_ns()
        status = "network"
        delay = 0
        try:
            status, delay, raw, wire = reader.page(job, token)
            if status == 200:
                category, txs = shared.validator(job, raw)
                packed = gzip.compress(raw, compresslevel=3, mtime=0)
                end = time.time_ns()
                with db:
                    db.execute(
                        "insert into pages values (?,?,?,?,?,?,?,?,?,?)",
                        (
                            job["key"],
                            lane,
                            job["first"],
                            start,
                            end,
                            category,
                            len(txs),
                            hashlib.sha256(raw).hexdigest(),
                            packed,
                            wire,
                        ),
                    )
                    db.execute(
                        "insert into attempts values(?,?,?,?,?,?)",
                        (job["key"], lane, start, end, "200", 0),
                    )
                shared.progress(lane)
                return
        except (OSError, http.client.HTTPException, EOFError):
            reader.close()
            status = "network"
        except (ValueError, TypeError, KeyError, AttributeError, zlib.error) as exc:
            labels = (
                "Wrong sorting or future transaction",
                "Account time is reversed",
                "Foreign or unfinalized transaction",
                "Broken transaction predecessor",
                "Broken account-state chain",
                "Invalid gzip page",
                "Expected base64 string",
                "Invalid hash",
                "Transaction limit",
                "Invalid body size",
                "Wrong type",
                "Malformed opcode",
                "Non-canonical unsigned integer",
            )
            why = next(
                (k for k in labels if str(exc).startswith(k)), type(exc).__name__
            )
            emit("Диагностика", lane, why)
            reader.close()
            status = "invalid_page"
        attempts += 1
        if status in (401, 403):
            for _ in range(3):
                emit(
                    f"!!! ОШИБКА ДОСТУПА С API-КЛЮЧОМ №{shared.slots[lane - 1]} • HTTP {status} !!!"
                )
            shared.cancel("Проверить авторизацию")
        elif status == "invalid_page" and attempts >= 3:
            shared.cancel(f"Непроверенная страница в потоке {lane}")
        elif status not in ("network", "invalid_page", 408, 429, 500, 502, 503, 504):
            shared.cancel(f"HTTP {status} в потоке {lane}")
        else:
            delay = max(
                delay,
                min(120, (10 if status == 429 else 2) * 2 ** min(6, attempts - 1)),
            )
            if status == 429 or delay > 0 and status in (503,):
                shared.pause(delay, status == 429)
            emit(f"Поток {lane} • {status} • повтор через {delay:.1f} с")
        with db:
            db.execute(
                "insert into attempts values(?,?,?,?,?,?)",
                (job["key"], lane, start, time.time_ns(), str(status), delay),
            )
        if shared.stop.wait(delay):
            return


def worker(shared, lane, token, jobs):
    try:
        with (
            contextlib.closing(connection(shared.database)) as db,
            contextlib.closing(Reader()) as cli,
        ):
            for job in jobs:
                if shared.stop.is_set():
                    return
                take(shared, cli, db, lane, token, job)
    except Exception as exc:  # noqa: BLE001 - prevent secrets from appearing in an error
        shared.cancel(f"Поток {lane} • {type(exc).__name__}")


def read_credentials(slots):
    if sys.stdin.isatty():
        import termios

        require(
            not termios.tcgetattr(sys.stdin)[3] & termios.ECHO,
            "Disable terminal echo before input",
        )
    ids = sorted(set(slots))
    require(
        len(slots) == WORKERS and ids and min(ids) > 0 and max(ids) <= WORKERS,
        "Bad key allocation",
    )
    emit(f"Ожидается закрытый ввод {len(ids)} ключей")
    values = [sys.stdin.readline().strip() for _ in ids]
    require(
        len(set(values)) == len(ids)
        and all(re.fullmatch(r"[a-fA-F0-9]{64}", v) for v in values),
        "Invalid key count or format",
    )
    by_id = dict(zip(ids, values, strict=True))
    return [by_id[i] for i in slots]


def collect(
    seconds, slots, *, planner=plan, expected=PIN, database=DB, validator=verify
):
    jobs, pin = planner()
    require(pin == expected and 0 < seconds <= 10800, "Unrecognized collection plan")
    with exclusive_reader():
        done = setup(database)
        require(done <= {r["key"] for r in jobs}, "Unplanned results")
        if len(done) == len(jobs):
            return
        values = read_credentials(slots)
        shared = Shared(len(jobs), len(done), seconds)
        shared.slots = slots
        shared.validator = validator
        shared.database = database
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: shared.stop.set())
        emit(f"Uranus • {WORKERS} потоков • сохранено {len(done)} из {len(jobs)}")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            work = [
                pool.submit(
                    worker,
                    shared,
                    i,
                    v,
                    [q for q in jobs if q["lane"] == i and q["key"] not in done],
                )
                for i, v in enumerate(values, 1)
            ]
            for item in work:
                item.result()
        del values
        if shared.done != shared.total:
            raise SystemExit("Состояние сохранено, требуется продолжение")


def audit(*, planner=plan, expected=PIN, database=DB, validator=verify):
    jobs, pin = planner()
    require(pin == expected, "Unexpected plan")
    state = {}
    chain = hashlib.sha256()
    with contextlib.closing(
        sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    ) as db:
        require(
            db.execute("pragma integrity_check").fetchone() == ("ok",),
            "Database integrity",
        )
        require(
            db.execute("select count(*) from pages").fetchone() == (len(jobs),),
            "Incomplete",
        )
        for task in jobs:
            k = task["key"]
            lane, t, st, end, status, n, h, packed, _wire = db.execute(
                "select lane,cutoff,started,finished,category,n,sha,packed,wire from pages where id=?",
                (k,),
            ).fetchone()
            raw = decoded(packed, True)
            category, txs = validator(task, raw)
            require(
                t == task["first"]
                and lane == task["lane"]
                and st <= end
                and h == hashlib.sha256(raw).hexdigest()
                and (status, n) == (category, len(txs)),
                "Evidence drift",
            )
            chain.update(encode([k, t, h, lane, st, end]))
            state[category] = state.get(category, 0) + 1
        summary = {
            "plan": pin,
            "commitment": chain.hexdigest(),
            "execution_allowed": False,
            "wallets": len(jobs),
            "status": state,
            "transactions": db.execute("select sum(n) from pages").fetchone()[0],
            "successful_wire_bytes": db.execute(
                "select sum(wire) from pages"
            ).fetchone()[0],
            "lanes": dict(db.execute("select lane,count(*) from pages group by lane")),
            "attempts": dict(
                db.execute("select status,count(*) from attempts group by status")
            ),
        }
    check_write(database.parent / "verified.json", encode(summary, pretty=True))
    print(json.dumps(summary))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["collect", "verify"])
    cli.add_argument("--seconds", type=int, default=5400)
    cli.add_argument("--slots", default="1,2,3,4,5,6,7,1,9")
    args = cli.parse_args()
    if args.command == "collect":
        collect(args.seconds, [int(i) for i in args.slots.split(",")])
    audit()
