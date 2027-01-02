"""One SQLite writer per shard, verified resumption and atomic offline merging."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .pages import MAX_WIRE, Page, Work, decode, following, unpack, validate
from .plan import PAGE_SIZE, ArchiveError, Job, Plan, digest, require

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(
 id INTEGER PRIMARY KEY CHECK(id=1), plan TEXT NOT NULL, shard INTEGER NOT NULL,
 source TEXT NOT NULL, wire INTEGER NOT NULL DEFAULT 0, retry_at REAL NOT NULL DEFAULT 0,
 failures INTEGER NOT NULL DEFAULT 0, probe TEXT
);
CREATE TABLE IF NOT EXISTS pages(
 account TEXT NOT NULL, pos INTEGER NOT NULL, count INTEGER NOT NULL,
 sha256 TEXT NOT NULL, payload BLOB NOT NULL,
 PRIMARY KEY(account,pos)
) WITHOUT ROWID;
"""
GUARD = 8_000_000


@contextmanager
def lock(path: Path):
    """Use a process lock separate from SQLite's short-lived transaction locks."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    file = path.with_suffix(".run.lock")
    require(
        not path.is_symlink() and not file.is_symlink(), "Нужны обычные файлы данных."
    )
    with file.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                if stream.tell() == 0:
                    stream.write(b"0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ArchiveError("Эту часть уже собирает другой процесс.") from None
        yield


@contextmanager
def writer(path: Path, plan: Plan, shard: int, source: str):
    """Check identity before touching an existing archive."""
    with lock(path), closing(sqlite3.connect(path)) as con:
        con.execute("PRAGMA trusted_schema=OFF")
        if con.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
            require(
                identity(con, plan)[:2] == (shard, source),
                "Другая часть или режим архива.",
            )
        init(con, plan, shard, source)
        yield con


def init(con, plan: Plan, shard: int, source: str):
    con.execute("PRAGMA trusted_schema=OFF")
    con.execute("PRAGMA journal_mode=DELETE")
    con.execute("PRAGMA synchronous=FULL")
    if shard:
        size = con.execute("PRAGMA page_size").fetchone()[0]
        con.execute(f"PRAGMA max_page_count={(plan.limit_mib * 2**20 - GUARD) // size}")
    # Do not leave a half-created database if power is lost during setup.
    with con:
        con.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
        con.execute(
            "INSERT OR IGNORE INTO meta(id,plan,shard,source) VALUES(1,?,?,?)",
            (plan.fingerprint, shard, source),
        )
        require(
            identity(con, plan)[:2] == (shard, source),
            "Часть или режим архива не совпадает.",
        )


def identity(con, plan: Plan):
    rows = con.execute("SELECT id,plan,shard,source,wire FROM meta LIMIT 2").fetchall()
    require(
        len(rows) == 1 and rows[0][:2] == (1, plan.fingerprint),
        "Другой план. Проверьте адреса, даты, число частей и каталог результата.",
    )
    _, _, shard, source, wire = rows[0]
    require(
        type(shard) is int
        and 0 <= shard <= plan.shards
        and source in ("demo", "toncenter")
        and type(wire) is int
        and wire >= 0,
        "Некорректные метаданные архива.",
    )
    return shard, source, wire


@contextmanager
def reader(path: Path):
    require(path.is_file() and not path.is_symlink(), "Не найден обычный файл архива.")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as con:
        con.execute("PRAGMA trusted_schema=OFF")
        con.execute("PRAGMA query_only=ON")
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_WIRE + 65536)
        con.execute("BEGIN")
        yield con


def save(con, work: Work, page: Page):
    con.execute(
        "INSERT INTO pages VALUES(?,?,?,?,?)",
        (work.job.account, work.offset, page.count, page.checksum, page.payload),
    )


def _checked_page(work, pos, count, checksum, packed):
    require(
        work is not None
        and type(pos) is int
        and work.offset == pos
        and type(count) is int
        and type(packed) is bytes,
        "Лишняя страница или пропуск в очереди.",
    )
    raw = unpack(packed)
    require(digest(raw) == checksum, "Контрольная сумма страницы не совпала.")
    doc = decode(raw)
    n, last = validate(work, doc)
    require(n == count, "Изменилось количество транзакций.")
    return doc["transactions"], Page(packed, checksum, count, last)


def verify(con, jobs, consume=None):
    """A short terminal page is required even if there were exactly 128*N rows."""
    require(
        con.execute("PRAGMA quick_check").fetchall() == [("ok",)], "Повреждён SQLite."
    )
    pending = {j.account: Work(j) for j in jobs}
    for account, pos, count, checksum, packed in con.execute(
        "SELECT account,pos,count,sha256,payload FROM pages ORDER BY account,pos"
    ):
        work = pending.get(account)
        _, page = _checked_page(work, pos, count, checksum, packed)
        if consume is not None:
            consume(work, page)
        nxt = following(work, count, page.last)
        if nxt:
            pending[account] = nxt
        else:
            del pending[account]
    return deque(pending.values())


def inspect(path: Path, plan: Plan, *, check: bool):
    with reader(path) as con:
        shard, source, wire = identity(con, plan)
        jobs = plan.part(shard) if shard else plan.jobs
        pages, transactions, done = con.execute(
            "SELECT count(*),coalesce(sum(count),0),coalesce(sum(count<?),0) FROM pages",
            (PAGE_SIZE,),
        ).fetchone()
        if check:
            require(len(verify(con, jobs)) == len(jobs) - done, "Итоги не совпадают.")
        return dict(
            shard=shard,
            source=source,
            done=done,
            jobs=len(jobs),
            pages=pages,
            transactions=transactions,
            wire=wire,
            checked=check,
            complete=done == len(jobs),
        )


def merge(plan: Plan, inputs: list[Path], target: Path, *, partial=False):
    """Only original parts of the same plan may be combined. Never replace a file."""
    require(
        inputs and not target.exists() and not target.is_symlink(),
        "Укажите части и новый путь для общей базы.",
    )
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    seen, source = set(), None
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "merge.sqlite3"
        with closing(sqlite3.connect(path)) as dst:
            for file in inputs:
                with reader(file) as src:
                    shard, mode, wire = identity(src, plan)
                    require(
                        shard > 0 and shard not in seen,
                        "Часть повторяется или уже объединена.",
                    )
                    if not seen:
                        source = mode
                        init(dst, plan, 0, source)
                    require(
                        source == mode, "Нельзя смешивать пример и сетевые результаты."
                    )
                    seen.add(shard)
                    with dst:
                        pending = verify(
                            src, plan.part(shard), lambda w, p: save(dst, w, p)
                        )
                        require(
                            partial or not pending,
                            "Незавершённая часть. Для неполной базы задайте --allow-partial.",
                        )
                        dst.execute("UPDATE meta SET wire=wire+?", (wire,))
            require(
                partial or len(seen) == plan.shards,
                "Отсутствуют части. Для неполной базы задайте --allow-partial.",
            )
        result = inspect(path, plan, check=True)
        os.link(path, target)
    return result


@dataclass(frozen=True, slots=True)
class ArchivedPage:
    """Verified JSON and the acquisition interval from the same SQLite snapshot."""

    job: Job
    source: str
    count: int
    checksum: str
    raw: bytes = field(repr=False)


def _account(con, plan: Plan, account: str) -> tuple[Job, str]:
    shard, source, _ = identity(con, plan)
    jobs = plan.part(shard) if shard else plan.jobs
    job = next((j for j in jobs if j.account == account), None)
    require(job is not None, "В этой части нет адреса.")
    return job, source


def read_page(plan: Plan, path: Path, account: str) -> ArchivedPage:
    """Read exactly one terminal page. Do not silently truncate longer windows."""
    with reader(path) as con:
        job, source = _account(con, plan, account)
        rows = con.execute(
            "SELECT pos,count,sha256,payload FROM pages WHERE account=? ORDER BY pos LIMIT 2",
            (account,),
        ).fetchall()
        require(
            len(rows) == 1
            and type(rows[0][0]) is int
            and rows[0][0] == 0
            and type(rows[0][1]) is int
            and 0 <= rows[0][1] < PAGE_SIZE
            and type(rows[0][3]) is bytes,
            "Нужна ровно одна завершённая страница. Проверьте период и состояние сбора.",
        )
        _, count, checksum, packed = rows[0]
        raw = unpack(packed)
        require(
            digest(raw) == checksum and validate(Work(job), decode(raw))[0] == count,
            "Неверная страница.",
        )
        return ArchivedPage(job, source, count, checksum, raw)


def scan_account(plan: Plan, path: Path, account: str, consume) -> tuple[Job, str]:
    """Visit one complete account in order. Never materialize its entire history."""
    with reader(path) as con:
        job, source = _account(con, plan, account)
        work = Work(job)
        for record in con.execute(
            "SELECT pos,count,sha256,payload FROM pages WHERE account=? ORDER BY pos",
            (account,),
        ):
            transactions, page = _checked_page(work, *record)
            for tx in transactions:
                consume(tx)
            work = following(work, page.count, page.last)
        require(work is None, "Архив не содержит последнюю страницу адреса.")
        return job, source


def export_page(plan: Plan, path: Path, account: str, target: Path):
    """Export the exact original bytes, preserving the existing CLI response."""
    data = read_page(plan, path, account)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(data.raw)
    return dict(
        account=account,
        start=data.job.start,
        end=data.job.end,
        transactions=data.count,
        sha256=data.checksum,
    )
