"""Strict, portable dataset definition. Credentials and worker settings stay out of IDs."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/collector.example.toml"

PAGE_SIZE = 128
FORMAT = "toncenter-v3-pages-1"


class ArchiveError(ValueError):
    """A safe, user-facing diagnostic. Never include a key or a response body."""


def require(ok, message):
    if not ok:
        raise ArchiveError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def address(text: str) -> str:
    require(
        isinstance(text, str)
        and re.fullmatch(r"(?:0|-1):[0-9A-Fa-f]{64}", text.strip()),
        "Нужен raw-адрес TON вида 0:… или -1:… (64 шестнадцатеричные цифры).",
    )
    return text.strip().upper()


def timestamp(value) -> int:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise ArchiveError(
                "Ожидается время ISO 8601 в UTC, например 2027-01-01T00:00:00Z."
            ) from None
    require(
        isinstance(value, datetime)
        and value.utcoffset() == timedelta(0)
        and not value.microsecond
        and 0 < value.timestamp() < 2**32,
        "Нужно UTC-время с точностью до секунды и зоной Z.",
    )
    return int(value.timestamp())


def utc(t: int) -> str:
    return datetime.fromtimestamp(t, UTC).isoformat().replace("+00:00", "Z")


class Job(NamedTuple):
    account: str
    start: int
    end: int

    def path(self, offset: int) -> str:
        require(
            type(offset) is int and offset >= 0 and offset % PAGE_SIZE == 0,
            "Некорректная позиция страницы.",
        )
        return "/api/v3/transactions?" + urlencode(
            {
                "account": self.account,
                "start_utime": self.start,
                "end_utime": self.end - 1,
                "sort": "asc",
                "limit": PAGE_SIZE,
                "offset": offset,
            }
        )


@dataclass(frozen=True)
class Plan:
    jobs: tuple[Job, ...]
    shards: int
    threads: int
    requests_per_second: float
    limit_mib: int

    @property
    def fingerprint(self) -> str:
        data = (FORMAT, PAGE_SIZE, self.shards, self.jobs)
        return digest(json.dumps(data, separators=(",", ":")).encode())

    def part(self, shard: int) -> tuple[Job, ...]:
        require(
            type(shard) is int and 1 <= shard <= self.shards,
            f"Нужен номер части от 1 до {self.shards}.",
        )
        return self.jobs[shard - 1 :: self.shards]


def _jobs(roster: Path, dataset: dict) -> tuple[Job, ...]:
    jobs = {}
    with roster.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        common = header == ["account"]
        require(
            common or header == ["account", "start_utc", "end_utc"],
            "Заголовок CSV должен быть account или account,start_utc,end_utc.",
        )
        expected = {"accounts", "shards"} | (
            {"start_utc", "end_utc"} if common else set()
        )
        require(
            set(dataset) == expected, "Задайте период либо в TOML, либо по строкам CSV."
        )
        for line in reader:
            if not line:
                continue
            require(
                len(line) == len(header),
                f"Неверное число полей CSV в строке {reader.line_num}.",
            )
            account = address(line[0])
            require(account not in jobs, f"Повтор адреса в строке {reader.line_num}.")
            start, end = (
                (dataset["start_utc"], dataset["end_utc"]) if common else line[1:]
            )
            job = Job(account, timestamp(start), timestamp(end))
            require(
                job.start < job.end,
                f"Пустой или обратный интервал в строке {reader.line_num}.",
            )
            jobs[account] = job
    require(jobs, "В плане нет адресов.")
    # Equal-sized partitions, stable under CSV reordering or a change of CPU count.
    return tuple(
        sorted(jobs.values(), key=lambda j: (digest(j.account.encode()), j.account))
    )


def load(path: Path) -> Plan:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    require(
        set(config) == {"dataset", "worker"},
        "В TOML нужны только секции dataset и worker.",
    )
    dataset, worker = config["dataset"], config["worker"]
    require(
        type(dataset) is dict
        and type(dataset.get("accounts")) is str
        and type(worker) is dict
        and set(worker) == {"threads", "requests_per_second", "limit_mib"},
        "Проверьте поля TOML по collector/configs/collector.example.toml. Ключ в файл не записывается.",
    )
    jobs = _jobs(path.parent / dataset["accounts"], dataset)
    shards = dataset["shards"]
    threads, rate, limit = (
        worker["threads"],
        worker["requests_per_second"],
        worker["limit_mib"],
    )
    require(
        type(shards) is int and 1 <= shards <= len(jobs),
        "Частей должно быть от одной до числа адресов.",
    )
    require(
        type(threads) is int and 1 <= threads <= 64, "threads должен быть от 1 до 64."
    )
    require(
        type(rate) in (float, int) and 0.01 <= rate <= 100,
        "requests_per_second должен быть от 0.01 до 100.",
    )
    require(
        type(limit) is int and 32 <= limit <= 2**23,
        "Недопустимый limit_mib (минимум 32).",
    )
    return Plan(jobs, shards, threads, float(rate), limit)
