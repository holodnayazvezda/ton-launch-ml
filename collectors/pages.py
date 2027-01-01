"""Validate the exact archived JSON, including account links between pages."""

from __future__ import annotations

import base64
import gzip
import io
import json
import re
import zlib
from typing import NamedTuple

from .plan import PAGE_SIZE, ArchiveError, Job, digest, require

MAX_WIRE = 4_000_000
MAX_RAW = 20_000_000


class ApiError(ArchiveError):
    """Treat errors in a JSON envelope like the corresponding HTTP status."""

    def __init__(self, value):
        self.status = int(value) if re.fullmatch(r"[45][0-9]{2}", str(value)) else 400
        super().__init__(f"Ошибка API {self.status}.")


class Work(NamedTuple):
    job: Job
    offset: int = 0
    previous: tuple | None = None


class Page(NamedTuple):
    payload: bytes
    checksum: str
    count: int
    last: tuple | None


def unpack(payload: bytes) -> bytes:
    require(0 < len(payload) <= MAX_WIRE, "Некорректный размер страницы.")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
            raw = stream.read(MAX_RAW + 1)
    except (OSError, EOFError, zlib.error):
        raise ArchiveError("Повреждён gzip.") from None
    require(0 < len(raw) <= MAX_RAW, "Слишком большая или пустая страница.")
    return raw


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Повтор поля JSON.")
        result[key] = value
    return result


def _nonfinite(_):
    raise ArchiveError("Неконечное число в JSON.")


def decode(raw: bytes) -> dict:
    try:
        doc = json.loads(raw, object_pairs_hook=_unique, parse_constant=_nonfinite)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ArchiveError("Некорректный JSON.") from None
    require(type(doc) is dict, "Ответ не является объектом JSON.")
    return doc


def _hash(value: str) -> str:
    require(
        type(value) is str
        and value.isascii()
        and len(value) == 44
        and len(base64.b64decode(value, validate=True)) == 32,
        "Неверный хеш TON.",
    )
    return value


def _lt(value) -> int:
    require(
        type(value) in (str, int)
        and re.fullmatch("[0-9]{1,20}", str(value))
        and 0 < int(value) < 2**64,
        "Некорректное логическое время.",
    )
    return int(value)


def validate(work: Work, doc: dict) -> tuple[int, tuple | None]:
    require(not doc.get("error") and doc.get("ok") is not False, "Ответ с ошибкой API.")
    rows = doc.get("transactions")
    require(type(rows) is list and len(rows) <= PAGE_SIZE, "Нет корректного списка транзакций.")
    prev = work.previous
    require((work.offset == 0) == (prev is None), "Нарушена граница страницы.")
    try:
        for row in rows:
            require(
                row["account"] == work.job.account
                and row["emulated"] is False
                and row["finality"] == "finalized"
                and type(row["now"]) is int
                and work.job.start <= row["now"] < work.job.end,
                "Нарушена финальность, адрес или интервал транзакции.",
            )
            current = (
                _hash(row["hash"]),
                _lt(row["lt"]),
                _hash(row["account_state_after"]["hash"]),
                row["now"],
            )
            if prev is not None:
                link = (
                    row["prev_trans_hash"],
                    _lt(row["prev_trans_lt"]),
                    row["account_state_before"]["hash"],
                )
                require(
                    link == prev[:3] and current[1] > prev[1] and current[3] >= prev[3],
                    "Разрыв цепочки транзакций или состояний.",
                )
            prev = current
    except (KeyError, TypeError, IndexError, base64.binascii.Error, UnicodeError):
        raise ArchiveError("Некорректная транзакция.") from None
    return len(rows), prev


def page(work: Work, raw: bytes) -> Page:
    require(0 < len(raw) <= MAX_RAW, "Неверный размер JSON.")
    doc = decode(raw)
    if doc.get("error") or doc.get("ok") is False or "transactions" not in doc:
        raise ApiError(doc.get("code"))
    count, last = validate(work, doc)
    packed = gzip.compress(raw, 5, mtime=0)
    require(len(packed) <= MAX_WIRE, "Сжатая страница превысила допустимый размер.")
    return Page(packed, digest(raw), count, last)


def following(work: Work, count: int, last: tuple | None) -> Work | None:
    if count == PAGE_SIZE:
        return Work(work.job, work.offset + count, last)
    return None
