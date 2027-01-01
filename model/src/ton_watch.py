# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["pytoniq-core==0.2.1"]
# ///
"""TON Watch. Read-only launch observations, four stakes, no trading API."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import re
import signal
import sys
import time

import ton_watch_protocol as w
from tonml.core import digest, encode, iso, require

io = w.io
NS = w.NS
models = w.models
NAME = re.compile("[a-z0-9][a-z0-9_-]{1,39}")
VERSION = "ton-watch-v1"
LOG = "events.jsonl"


def directory(name):
    require(NAME.fullmatch(name or ""), "Use a session name of 2-40 letters or digits")
    p = w.BASE / "runs" / name
    require(p.resolve() == p, "Unsafe directory")
    return p


def log(msg):
    print(msg, flush=True)


def human(response):
    def fmt(profile, key):
        if profile["status"] == "blocked":
            return "блок."
        v = profile.get(key)
        return "—" if v is None else f"{100 * v:.3f}%"

    a = response["prefix"]["profiles"]
    b = response["pressure"]
    lines = ["TON               0,1        0,5          1          2"]
    for title, tag, group in [
        ("Prefix", "p_confirmed_up20", a),
        ("Boost", "boost", b and b["profiles"]),
        ("Pressure", "pressure", b and b["profiles"]),
    ]:
        if group is not None:
            lines.append(
                f"{title:<11}"
                + "".join(f"{fmt(group[k], tag):>11}" for k in models.STAKES)
            )
    if not b:
        lines.append("История участников недоступна · " + str(response["reason"]))
    return "\n".join(lines)


def forecast(q, engine):
    result = engine.forecast(q["prefix"])
    a = result["prefix"]
    require(
        result["execution_allowed"] is False
        and result["delivery_verified"] is False
        and result["shadow_only"] is True
        and a["t0"] == q["t0"]
        and a["token_sha256"] == io.sha(q["jetton"].encode())
        and a["prefix_sha256"] == io.sha(encode(q["prefix"])),
        "Output does not match observation",
    )
    return result


def wire_input(name):
    require(NAME.fullmatch(name or ""), "Wire name")
    path = w.wire.BASE / name
    data = path / "frames.jsonl"
    require(
        path.resolve() == path
        and data.resolve() == data
        and data.is_file()
        and not (path / "seal.json").exists(),
        "No active stream",
    )
    return data


def append_frame(raw, book, now):
    try:
        pairs = w.factory(raw)
        return {"discovered": book.install(pairs, now)}
    except w.PARSE_ERRORS as exc:
        book.errors["frame"] += 1
        return {"error": type(exc).__name__}


def show_status(book, n):
    t = book.progress()
    log(
        f"{iso(time.time_ns() // NS)} · GET {n} · найдено {t['factory']} · активаций {t['activations']} · с прогнозом {t['scored']} · уточнений с изменением {t['changed']} · пропущено запросов {t['skipped']}"
    )


def write_forecast(root, q, result, n, job, first, asked, stop, scored):
    payload = {
        **w.SAFE,
        "seq": n,
        "offset": job.offset,
        "scored": scored,
        "observation": q,
        "result": result,
    }
    out = root / "predictions" / f"{n:06}.json"
    raw = encode(payload)
    io.publish_once(out, raw)
    written = w.stamp()
    require(out.read_bytes() == raw, "Prediction readback failed")
    ack = w.stamp()
    return {
        "file_sha256": io.sha(raw),
        "written": written,
        "ack": ack,
        **w.timing(q["t0"], first, asked, ack, stop),
    }


class Session:
    def __init__(self, root, stream, mode, seconds, model, transport):
        self.root = root
        self.stream = stream
        self.model = model
        self.transport = transport
        self.seq = self.total = self.failures = self.attempts = 0
        self.wire_seq = 0
        if stream is not None:
            stream.seek(0, 2)
        self.next_get = 0
        self.timely = set()
        self.t0 = w.stamp()
        self.end = w.utc(self.t0) + seconds * NS
        self.book = w.Schedule(w.utc(self.t0), self.end, stream is None)
        self.document = {
            "schema": VERSION,
            "plan": w.PLAN,
            "run": root.name,
            "code": w.version(),
            "opened": self.t0,
            "deadline_ns": self.end,
            "wire": mode,
            "start_byte": stream.tell() if stream is not None else None,
            "models": w.MODELS,
            **w.SAFE,
        }
        self.wire_end = self.document["start_byte"]
        io.publish_once(root / "open.json", encode(self.document))

    def event(self, data):
        self.seq += 1
        io.append(self.log, {"seq": self.seq, **data})

    def receive(self):
        for _ in range(128):
            pos = self.stream.tell()
            line = self.stream.readline(6 * 1024**2)
            if not line or not line.endswith(b"\n"):
                require(len(line) < 6 * 1024**2, "Oversized record")
                self.stream.seek(pos)
                return
            record, _ = w.decode_frame(line)
            require(self.wire_seq == 0 or record["seq"] == self.wire_seq + 1, "WS gap")
            triggered = w.trigger(line)
            stamp = w.stamp()
            if w.utc(stamp) >= self.end:
                self.stream.seek(pos)
                return
            self.wire_seq = record["seq"]
            self.wire_end = self.stream.tell()
            if not triggered:
                continue
            require(
                record["mono_ns"] <= w.mono(stamp)
                and record["utc_ns"] <= w.utc(stamp) + w.DRIFT,
                "WS before receipt",
            )
            summary = append_frame(line, self.book, w.utc(stamp))
            self.event(
                {
                    "event": "wire",
                    "clock": stamp,
                    "position": pos,
                    "line": record,
                    "sha256": io.sha(line),
                    "result": summary,
                }
            )
            for a in summary.get("discovered", []):
                log(f"Factory · {a[:12]}… · ожидаю подтверждение активации")
            if "error" in summary:
                log("Factory · не удалось подтвердить сообщение · " + summary["error"])

    def attempt(self, job, start):
        begin, end, limit = self.book.bounds(job, w.utc(start))
        record = {
            "kind": job.kind,
            "account": job.account,
            "query_from": begin,
            "query_to_exclusive": end,
            "limit": limit,
        }
        url = io.request_url(job.account, begin, end, limit)
        budget = min(
            io.HTTP_BUDGET, job.deadline - max(w.utc(start), w.utc_mono(start, self.t0))
        )
        require(budget > 0, "Clock moved past deadline")
        response, raw = self.transport(url, budget)
        received = w.stamp()
        self.total += len(raw)
        self.attempts += 1
        n = self.attempts
        record.update(response)
        record.setdefault("status", None)
        record.setdefault("encoding", None)
        wait, self.failures = w.backoff(record, self.failures)
        self.next_get = max(
            w.mono(record.get("get_started", start)) + io.GAP,
            w.mono(received) + (wait or 0),
        )
        entry = {
            "event": "http",
            "request": n,
            "job": dataclasses.asdict(job),
            "clock": start,
            "received": received,
            "meta": record,
            "sha256": io.sha(raw),
            "size": len(raw),
            "backoff_ns": wait,
        }
        if raw:
            io.publish_once(self.root / "http" / f"{n:06}.bin", raw)
        summary, payload = self.book.observe(job, record, raw, w.utc(received))
        entry["parsed"] = summary
        if payload is not None:
            result = forecast(payload, self.model)
            scored = w.stamp()
            entry["delivery"] = write_forecast(
                self.root, payload, result, n, job, self.t0, start, self.end, scored
            )
            self.book.delivered[job.account] += 1
            ack = entry["delivery"]
            if ack["timely"]:
                self.timely.add(job.account)
        self.event(entry)
        if payload is not None:
            state = "до +20" if ack["timely"] else "поздно или часы не согласованы"
            mark = " · данные изменились" if summary["changed"] else ""
            log(
                f"{iso(payload['t0'])} · {job.account} · +{job.offset} с · {state} · {ack['after15_ms'] / 1000:.3f} с после границы{mark}"
            )
            if self.book.delivered[job.account] == 1 or summary["changed"]:
                log(human(result))
        elif "activation" in summary:
            log(
                f"{iso(summary['activation'])} · {job.account[:12]}… · активация подтверждена"
            )
        elif wait:
            log(f"Сеть · HTTP {record['status'] or '—'} · пауза {wait / NS:.1f} с")
        elif "error" in summary:
            log(f"{job.kind} · вход не подтверждён · {summary['error']}")
        if wait is None:
            return "http_refusal"
        return None

    def loop(self):
        next_report = w.mono(self.t0) + 60 * NS
        while True:
            if self.total + io.MAX_BODY + 1 > w.LIMIT:
                return "budget"
            now = w.stamp()
            if abs(w.utc(now) - w.utc_mono(now, self.t0)) > w.DRIFT:
                return "drift"
            if max(w.utc(now), w.utc_mono(now, self.t0)) + w.GRACE >= self.end:
                return "finished"
            if self.stream is not None:
                self.receive()
            now = w.stamp()
            if w.mono(now) >= next_report:
                show_status(self.book, self.attempts)
                next_report = w.mono(now) + 60 * NS
            if w.mono(now) >= self.next_get:
                job = self.book.choose(w.utc(now))
                if job:
                    halt = self.attempt(job, now)
                    if halt:
                        return halt
                    continue
            time.sleep(0.025 if self.stream is not None or self.book.pending else 0.15)

    def capture(self):
        with (self.root / LOG).open("xb") as file:
            self.log = file
            try:
                reason = self.loop()
            except KeyboardInterrupt:
                reason = "interrupt"
        end = w.stamp()
        self.book.expire(w.utc(end))
        report = {
            "schema": VERSION,
            "header": digest(self.root / "open.json"),
            "events": digest(self.root / LOG),
            "lines": self.seq,
            "requests": self.attempts,
            "bytes": self.total,
            "finished": end,
            "reason": reason,
            "progress": self.book.progress(),
            "locally_timely": len(self.timely),
            "wire_last_seen": self.wire_seq,
            "end_byte": self.wire_end,
            **w.SAFE,
        }
        seal = encode(report)
        io.publish_once(self.root / "seal.json", seal)
        show_status(self.book, self.attempts)
        log("Локальная запись завершена · " + reason + " · " + self.root.name)
        log("seal " + io.sha(seal))
        return 0 if reason in ("finished", "interrupt") else 2


def stopped(_signum, _frame):
    raise KeyboardInterrupt


def live(name, seconds, wire_name, engine):
    require(type(seconds) is int and 30 <= seconds <= 7200, "Duration")
    path = directory(name)
    os.umask(0o077)
    signal.signal(signal.SIGTERM, stopped)
    with io.exclusive_reader(), contextlib.ExitStack() as stack:
        frames = None
        if wire_name:
            frames = stack.enter_context(wire_input(wire_name).open("rb"))
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        (path / "http").mkdir()
        (path / "predictions").mkdir()
        state = Session(
            path, frames, wire_name, seconds, engine, io.http_transport(time)
        )
        log(
            f"Наблюдение {name} · до {iso(state.end // NS)} · "
            + ("WebSocket и GET" if frames else "публичный GET")
        )
        log(f"Журнал {path / LOG}")
        return state.capture()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo", action="store_true", help="Синтетический пример, без сети"
    )
    mode.add_argument(
        "--live", action="store_true", help="Получать публичные данные TON Center"
    )
    mode.add_argument(
        "--verify", metavar="SHA256", help="Проверить запись без запроса в сеть"
    )
    parser.add_argument("--run", help="Имя папки наблюдения")
    parser.add_argument("--seconds", type=int, default=900, help="От 30 до 7200 секунд")
    parser.add_argument(
        "--wire", help="Папка активной подписки ton_r2_wire, по умолчанию не нужна"
    )
    args = parser.parse_args()
    w.plan()
    if args.verify:
        from ton_watch_verify import verify

        doc = verify(directory(args.run), args.verify)
        log(encode(doc, pretty=True).decode())
        return 0
    engine = models.load(fast=True)
    log(
        "Только наблюдение · вероятность чистого роста ≥20% при условной выплате · без ордеров"
    )
    log("Первые 15 с · модельная покупка на +20 с · продажа на +80 с")
    if args.demo:
        log("Демонстрационные данные")
        log(human(engine.forecast(models.decode(models.sample()))))
        return 0
    return live(args.run, args.seconds, args.wire, engine)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileExistsError:
        log("Имя сеанса занято. Выберите новое имя для --run.")
        sys.exit(2)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
        ImportError,
        RuntimeError,
        IndexError,
        w.wire.Stop,
    ) as exc:
        log("Наблюдение остановлено. " + type(exc).__name__ + " · " + str(exc)[:155])
        sys.exit(2)
