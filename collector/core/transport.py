"""One fixed read-only origin. Neither headers nor error bodies reach the archive."""

from __future__ import annotations

import email.utils
import getpass
import http.client
import os
import re
import ssl
import sys
import time
import warnings
from dataclasses import dataclass

from .pages import MAX_WIRE, ApiError, Page, Work, page, unpack
from .plan import ArchiveError

HOST = "toncenter.com"


@dataclass(frozen=True)
class Response:
    status: int
    wire: int = 0
    data: Page | None = None
    wait: float = 0


def read_key() -> str:
    value = os.getenv("TONCENTER_API_KEY", "").strip()
    if not value and sys.stdin.isatty():
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                value = getpass.getpass("TONCENTER_API_KEY (ввод скрыт) > ").strip()
            except getpass.GetPassWarning:
                raise ArchiveError(
                    "Скрытый ввод недоступен. Используйте окружение процесса."
                ) from None
    if not re.fullmatch(r"[a-zA-Z0-9._-]{16,256}", value):
        raise ArchiveError("Нужен корректный TONCENTER_API_KEY в окружении или скрытом вводе.")
    return value


def retry_after(value: str | None) -> float:
    if not value:
        return 0
    try:
        if value.strip().isdigit():
            return float(int(value))
        return max(0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError, OSError):
        return 0


def fetch(work: Work, key: str) -> Response:
    conn = http.client.HTTPSConnection(HOST, timeout=16, context=ssl.create_default_context())
    size = 0
    try:
        conn.request(
            "GET",
            work.job.path(work.offset),
            headers={
                "X-API-Key": key,
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "User-Agent": "TON-Research-Archive/2.0",
                "Connection": "close",
            },
        )
        result = conn.getresponse()
        wait = retry_after(result.getheader("Retry-After"))
        if result.status != 200:
            return Response(result.status, wait=wait)
        body = result.read(MAX_WIRE + 1)
        size = len(body)
        if size > MAX_WIRE:
            raise ArchiveError("Ответ слишком большой. Сократите интервал.")
        if not body or result.length or result.headers.get_content_type() != "application/json":
            return Response(0, size)
        encoding = (result.getheader("Content-Encoding") or "identity").lower()
        if encoding not in {"identity", "gzip"}:
            raise ArchiveError("Неизвестная кодировка ответа.")
        raw = unpack(body) if encoding == "gzip" else body
        if key.encode() in raw:
            raise ArchiveError("Ответ содержит учётные данные. Запись запрещена.")
        try:
            return Response(200, size, page(work, raw))
        except ApiError as exc:
            return Response(exc.status, size, wait=wait)
    except (OSError, EOFError, http.client.HTTPException):
        return Response(0, size)
    finally:
        conn.close()
