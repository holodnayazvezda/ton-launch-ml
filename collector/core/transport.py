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
from contextlib import ExitStack, contextmanager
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

    @property
    def retryable(self) -> bool:
        return self.status in (0, 408, 425, 429) or 500 <= self.status < 600


def _secret(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value and sys.stdin.isatty():
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                value = getpass.getpass(f"{name} (ввод скрыт) > ").strip()
            except getpass.GetPassWarning:
                raise ArchiveError(
                    "Скрытый ввод недоступен. Используйте окружение процесса."
                ) from None
    return value


def read_keys(multi: bool) -> list[tuple[int, str]]:
    """Position numbers are stable even if a key has been explicitly disabled."""
    if not multi:
        key = _secret("TONCENTER_API_KEY")
        if not re.fullmatch(r"[a-zA-Z0-9._-]{16,256}", key):
            raise ArchiveError(
                "Нужен корректный TONCENTER_API_KEY в окружении или скрытом вводе."
            )
        return [(1, key)]
    slots = _secret("TONCENTER_KEYS_1_8").split()
    keys = [(i, key) for i, key in enumerate(slots, 1) if key != "-"]
    if (
        len(slots) != 8
        or not keys
        or len({key.lower() for _, key in keys}) != len(keys)
        or not all(re.fullmatch(r"[0-9a-fA-F]{64}", key) for _, key in keys)
    ):
        raise ArchiveError(
            "Нужны восемь позиций через пробел. Дефис отключает ключ. Повторы запрещены."
        )
    return keys


@dataclass(slots=True, repr=False)
class _Client:
    key: str
    connection: http.client.HTTPSConnection

    def __call__(self, work: Work) -> Response:
        return fetch(work, key=self.key, conn=self.connection)


@contextmanager
def clients(threads: int, multi: bool):
    """Reuse a private HTTPS connection per logical worker. Only the key number is logged."""
    keys = read_keys(multi)
    if len(keys) > threads:
        raise ArchiveError("Число активных ключей превышает threads.")
    context = ssl.create_default_context()
    with ExitStack() as stack:
        workers = []
        for i in range(threads):
            number, secret = keys[i % len(keys)]
            conn = http.client.HTTPSConnection(HOST, timeout=16, context=context)
            stack.callback(conn.close)
            workers.append((number, _Client(secret, conn)))
        yield workers


def retry_after(value: str | None) -> float:
    if not value:
        return 0
    try:
        if value.strip().isdigit():
            return float(int(value))
        return max(
            0, email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        )
    except (TypeError, ValueError, OverflowError, OSError):
        return 0


def fetch(work: Work, *, key: str, conn: http.client.HTTPSConnection) -> Response:
    reusable = False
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
                "Connection": "keep-alive",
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
        if (
            not body
            or result.length
            or result.headers.get_content_type() != "application/json"
        ):
            return Response(0, size)
        encoding = (result.getheader("Content-Encoding") or "identity").lower()
        if encoding not in {"identity", "gzip"}:
            raise ArchiveError("Неизвестная кодировка ответа.")
        raw = unpack(body) if encoding == "gzip" else body
        if key.encode() in raw:
            raise ArchiveError("Ответ содержит учётные данные. Запись запрещена.")
        try:
            result_page = page(work, raw)
            reusable = not result.will_close
            return Response(200, size, result_page)
        except ApiError as exc:
            return Response(exc.status, size, wait=wait)
    except (OSError, EOFError, http.client.HTTPException):
        return Response(0, size)
    finally:
        if not reusable:
            conn.close()
