"""Portable display of the first actual acquisition session, with recorded timing."""

from __future__ import annotations

import json
from pathlib import Path

from tonml.core import digest, iso, read, require

from . import portable, sources

TRIAL = sources.HOME / "onair" / "trial01"


def material(directory, stamp):
    summary = read(directory / "summary.json", stamp)
    cfg = read(directory / "open.json", summary["open"])
    log = directory / "requests.jsonl"
    version = portable.configuration()[3]
    require(
        digest(log) == summary["ledger"]
        and cfg["revision"] == version
        and not summary["execution_allowed"]
        and not cfg["execution_allowed"]
        and summary["reason"] == "finished",
        "Different acquisition",
    )
    rows = []
    for i, rec in enumerate(map(json.loads, log.read_bytes().splitlines()), 1):
        require(rec["n"] == i, "Disordered reads")
        if rec["size"]:
            page = directory / "pages" / f"{i:06}.bin"
            require(
                digest(page) == rec["sha"] and page.stat().st_size == rec["size"],
                "Page changed",
            )
        if "score" not in rec:
            continue
        proof = rec["score"]
        result = read(directory / "scores" / f"{i:06}.json", proof["sha"])
        require(
            result["v3_plus"]["sha256"] == version
            and not result["execution_allowed"]
            and result["v3_plus"]["weights_precede_launch"],
            "Score predates release",
        )
        slug = result["token_sha256"]
        outcome = summary["summary"]["scores"][slug]
        rows.append(
            {
                "t0": iso(result["t0"]),
                "observed_at": rec["job"]["offset"],
                "time_token_s": 15 + proof["after15_ms"] / 1000,
                "before_entry": proof["timely"],
                "confirmed_by_close": outcome["confirmed_in_time"],
                "confirmation": outcome["confirmed_ontime_file"] == f"{i:06}.json",
                "conflict": outcome["had_conflict"],
                "row": result,
            }
        )
    require(
        len(rows) == summary["summary"]["latency"]["n"]
        and rows
        and summary["summary"]["requests"] == i,
        "Missing entries",
    )
    return {
        "version": version,
        "session": stamp,
        "recorded": True,
        "recomputed": False,
        "timestamps_verified_on_chain": False,
        "execution_allowed": False,
        "reads": rows,
    }


def read_example():
    from .record_pin import SESSION

    return material(TRIAL, SESSION)


def describe(record):
    from .cli import explain, forecast

    yield "Реальный журнал наблюдения за Uranus · время записи сохранено"
    yield "Это воспроизведение файла. Команда не обращается в сеть."
    reported = set()
    for entry in record["reads"]:
        r = entry["row"]
        token = r["token_sha256"]
        if token not in reported:
            yield f"Запуск {entry['t0']} · {token[:12]}"
            reported.add(token)
        decision = r["v3_plus"]["policy"]["state"]
        milestone = (
            "вовремя"
            if entry["before_entry"] and not r["over_budget"]
            else "опоздание, не учитывается"
        )
        yield f"  Запрос +{entry['observed_at']} с · запись на {entry['time_token_s']:.3f} с · расчёт {r['local_inference_ns'] / 1e6:.2f} мс · {milestone} · {decision}"
    for token in sorted(reported):
        latest = next(
            x for x in reversed(record["reads"]) if x["row"]["token_sha256"] == token
        )
        if latest["confirmed_by_close"] and not latest["conflict"]:
            accepted = [
                item
                for item in record["reads"]
                if item["row"]["token_sha256"] == token and item["confirmation"]
            ]
            require(
                len(accepted) == 1
                and accepted[0]["before_entry"]
                and not accepted[0]["row"]["over_budget"],
                "No timely confirmation",
            )
            yield "Два чтения совпали до 20-й секунды."
            yield from forecast(accepted[0]["row"])
        else:
            yield "Подтверждения к моменту входа нет."
    yield from explain()


def build():
    from . import observer

    observer.verify(TRIAL)
    sha = digest(TRIAL / "summary.json")
    stats = material(TRIAL, sha)
    sources.check_write(
        Path(__file__).with_name("record_pin.py"),
        (
            '"""Immutable record of the first observation session."""\n\nSESSION = "'
            + sha
            + '"\n'
        ).encode(),
    )
    print(sha, len(stats["reads"]), flush=True)


if __name__ == "__main__":
    import sys

    from ton_v2 import corpus as c

    sys.addaudithook(c.offline)
    build()
