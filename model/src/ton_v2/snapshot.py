"""Read-only input preparation for TON V2. Fixed origin, no credentials, no scoring.

Usage: python -m ton_v2.snapshot --minutes 30 --out my-window
API: https://docs.ton.org/api/v3/blockchain-data/get-transactions
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from tonml.core import encode, iso, require

from . import release

URL = "https://toncenter.com/api/v3/transactions"
MAX_RECORDS = 100
MAX_BYTES = 120_000_000
LIMIT_BODY = 8_000_000
GAP = 1.35


class RefuseRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Reader:
    """Bounded public GET reader. A truncated or failed window cannot produce a jobs file."""

    def __init__(self):
        self.clock = 0.0
        self.calls = 0
        self.total = 0
        self.client = build_opener(RefuseRedirects())

    def __call__(self, query):
        url = URL + "?" + urlencode(query)
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "User-Agent": "TON-V2-Input-Window/1.0",
            },
        )
        for attempt in range(3):
            delay = self.clock - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            require(
                self.calls < 256 and self.total < MAX_BYTES, "Request budget exceeded"
            )
            self.clock = time.monotonic() + GAP
            self.calls += 1
            try:
                with self.client.open(request, timeout=20) as response:
                    require(
                        response.status == 200
                        and response.geturl() == url
                        and response.headers.get_content_type() == "application/json"
                        and response.headers.get("Content-Encoding", "identity").lower()
                        == "identity",
                        "Unexpected HTTPS response",
                    )
                    data = response.read(min(LIMIT_BODY, MAX_BYTES - self.total) + 1)
                    self.total += len(data)
                    require(
                        0 < len(data) <= LIMIT_BODY and self.total <= MAX_BYTES,
                        "Payload limit",
                    )
                    return data
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status == 429:
                    raise RuntimeError(
                        "TON Center ограничил частоту запросов. Повторите сбор позже."
                    ) from None
                if status not in (408, 500, 502, 503, 504):
                    raise RuntimeError(
                        f"TON Center вернул HTTP {status}. Окно не сохранено."
                    ) from None
            except (OSError, URLError, HTTPException):
                pass
            self.clock = max(self.clock, time.monotonic() + 2 ** (attempt + 1))
        raise RuntimeError("Нет ответа после трёх попыток. Окно не сохранено.")


def parse(text):
    val = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    stamp = int(val.timestamp())
    require(iso(stamp) == text, "UTC format")
    return stamp


def bad_number(value):
    raise ValueError("Non-finite number")


def write(path, data):
    with path.open("xb") as f:
        f.write(data)
    return sha256(data).hexdigest()


def query(reader, feed, account, start, stop, requests, *, first=False):
    require(
        start < stop
        and feed.idx.address(account) == account
        and feed.API == URL
        and feed.idx.LIMIT == 1000,
        "Invalid TON input",
    )
    limit = 1 if first else feed.idx.LIMIT
    q = {
        "account": account,
        "start_utime": start,
        "end_utime": stop - 1,
        "sort": "asc",
        "limit": limit,
        "offset": 0,
    }
    raw = reader(q)
    require(0 < len(raw) <= LIMIT_BODY, "Too large")
    parsed = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=feed.idx.unique,
        parse_constant=bad_number,
    )
    rows = parsed["transactions"]
    require(
        type(rows) is list and len(rows) <= limit and (first or len(rows) < limit),
        "Truncated or malformed page",
    )
    stamps = []
    for tx in rows:
        require(
            tx["account"] == account
            and type(tx["now"]) is int
            and start <= tx["now"] < stop
            and tx["emulated"] is False
            and tx["finality"] == "finalized",
            "Unverified transaction",
        )
        stamps.append(feed.idx.number(tx["lt"]))
    require(stamps == sorted(set(stamps)), "Nonmonotone transaction page")
    requests.append(
        {
            "sha256": sha256(raw).hexdigest(),
            "rows": len(rows),
            "bytes": len(raw),
            "start": start,
            "stop": stop,
            "received_ns": time.time_ns(),
        }
    )
    return rows


def collect(out, start, end, reader):
    """One synchronous acquisition. Publish the completed directory only after validation."""
    dep, first = release.core.adapter()
    feed = first.probe.feed
    require(
        type(start) is int
        and type(end) is int
        and 0 < end - start <= 3600
        and end <= time.time() - 120
        and start * 10**9 >= release.core.published.ISSUED_NS,
        "Use a closed interval up to an hour",
    )
    target = Path(out).absolute()
    target = target.parent.resolve(strict=True) / target.name
    require(
        not os.path.lexists(target)
        and target.resolve() == target
        and target.parent.is_dir(),
        "Expected new directory",
    )
    jobs = []
    excluded = 0
    requests = []
    with TemporaryDirectory(dir=target.parent, prefix=".ton-input-") as staging:
        folder = Path(staging) / "checked"
        folder.mkdir(mode=0o700)
        rows = query(reader, feed, feed.FACTORY, start, end, requests)
        pairs = feed.factory_candidates(rows)
        require(len(pairs) <= MAX_RECORDS, "Window too busy, reduce its duration")
        factory = {a: r for r in rows for a in feed.factory_candidates([r])}
        require(set(factory) == set(pairs), "Deployment roster mismatch")
        for i, (account, pair) in enumerate(pairs.items(), 1):
            origin = pair[0]["factory_tx"]["chain_utc"]
            activation = query(
                reader, feed, account, origin, origin + 60, requests, first=True
            )
            require(len(activation) == 1, "Missing activation")
            tx = activation[0]
            require(
                feed.idx.number(tx["prev_trans_lt"]) == 0,
                "Incomplete transaction history",
            )
            if not feed.idx.successful(tx):
                require(tx["description"]["aborted"] is True, "Unverified activation")
                excluded += 1
                continue
            ts = tx["now"]
            early = query(reader, feed, account, ts, ts + 15, requests)
            require(
                early and early[0]["hash"] == tx["hash"] and early[0]["lt"] == tx["lt"],
                "Activation changed",
            )
            paths = [f"{i:03d}-{kind}.bin" for kind in ("factory", "prefix")]
            pins = [
                write(folder / name, encode({"transactions": data}))
                for name, data in zip(paths, ([factory[account]], early), strict=True)
            ]
            # Strict input decoding is independent of the model. Do not emit forecasts here.
            view = release.core.parse_pair(
                (dep, first), folder / paths[0], folder / paths[1], pins
            )
            require(
                view["prefix"]["launch"]["account"] == account
                and view["prefix"]["through_utc_exclusive"] == ts + 15,
                "Different token or age",
            )
            jobs.append(
                {
                    "id": f"ton-{ts}-{i:03d}",
                    "readings": [
                        {"factory": paths[0], "prefix": paths[1], "sha256": pins}
                    ],
                }
            )
        require(len(jobs) + excluded == len(pairs), "Lost deployment")
        note = {
            "schema": "ton-input-v2",
            "source": URL,
            "start": iso(start),
            "end_exclusive": iso(end),
            "factory_rows": len(rows),
            "deployments": len(pairs),
            "aborted": excluded,
            "launches": len(jobs),
            "jobs_sha256": write(folder / "jobs.jsonl", b"".join(map(encode, jobs))),
            "queries": requests,
            "timeliness_verified": False,
            "input_completeness_verified": False,
            "execution_allowed": False,
            "scored": False,
        }
        write(folder / "snapshot.json", encode(note, pretty=True))
        require(not os.path.lexists(target), "Destination already exists")
        folder.rename(target)
    return note


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    args.add_argument(
        "--out", type=Path, required=True, help="Новый каталог для проверенного окна"
    )
    args.add_argument(
        "--minutes", type=int, default=30, help="Длительность окна от 1 до 60 минут"
    )
    args.add_argument(
        "--end",
        help="Исключающая граница UTC вида 2026-12-30T23:00:00Z. По умолчанию две минуты назад",
    )
    opt = args.parse_args(argv)
    if not 1 <= opt.minutes <= 60:
        args.error("Допустимо от 1 до 60 минут")
    try:
        end = parse(opt.end) if opt.end else int(time.time()) - 120
        start = end - 60 * opt.minutes
        reader = Reader()
        print(
            f"Публичное окно TON Center {iso(start)} … {iso(end)}. Только чтение.",
            flush=True,
        )
        doc = collect(opt.out, start, end, reader)
        print(
            f"Запусков {doc['launches']}. Запросов {reader.calls}. Загружено {reader.total} байт."
        )
        print("Файл заданий", opt.out / "jobs.jsonl")
        if not doc["launches"]:
            print("В указанном окне доступных запусков нет.")
        return 0
    except (release.Reject, RuntimeError) as error:
        print("Сбор остановлен.", str(error), file=sys.stderr)
    except (
        OSError,
        ValueError,
        TypeError,
        ArithmeticError,
        IndexError,
        KeyError,
        ImportError,
        AssertionError,
    ):
        print(
            "Окно не сохранено. Проверьте сеть, свободное имя каталога, формат времени и версию данных.",
            file=sys.stderr,
        )
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
