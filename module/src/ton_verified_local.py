"""Локальный расчёт TON Risk и Clocks по двум страницам TON Center v3.

Проверяет внутреннюю согласованность. Внешние SHA-256 закрепляют байты, но
не доказывают подлинность индекса, полноту хвоста и время получения.
Никаких запросов к сети, автоматического обновления, записи или исполнения.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import time
import zlib
from hashlib import sha256

import ton_horizon_display as clocks
import ton_risk_display as panel
from tonml.core import encode

RISK = "981e7dc30b13cc5cde34d73b394cf984797bb86e5745c9e1a3341762e42c46ef"
HORIZON = "ba9e03f64e5525fe854c3c6f9c3b024e10d96dd36b0b05bb507e3b6adecb9980"
risk, horizon = panel.model, clocks.model
levels, prefix = risk.levels, risk.prefix


class Reject(ValueError):
    """Only these fixed messages may be printed for user-supplied pages."""


def _need(condition, reason):
    if not condition:
        raise Reject(reason)


def _bytes(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as file:
        before = os.fstat(fd)
        _need(
            stat.S_ISREG(before.st_mode) and 0 < before.st_size <= limit,
            "Размер или тип файла",
        )
        raw = file.read(before.st_size + 1)
        after = os.fstat(fd)
        _need(
            len(raw) == before.st_size == after.st_size
            and before.st_mtime_ns == after.st_mtime_ns
            and before.st_ctime_ns == after.st_ctime_ns,
            "Файл изменился при чтении",
        )
    return raw


def _finite(value):
    number = float(value)
    _need(math.isfinite(number), "Недопустимое число JSON")
    return number


def _page(raw, idx, account=None):
    if raw.startswith(b"\x1f\x8b"):
        unpack = zlib.decompressobj(31)
        raw = unpack.decompress(raw, idx.MAX_BODY + 1)
        _need(
            unpack.eof
            and not unpack.unused_data
            and not unpack.unconsumed_tail
            and len(raw) <= idx.MAX_BODY,
            "Повреждённый или слишком большой gzip",
        )
    obj = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=idx.unique,
        parse_constant=_finite,
        parse_float=_finite,
    )
    _need(
        type(obj) is dict
        and obj.keys() <= {"transactions", "address_book", "metadata"}
        and all(type(obj.get(k, {})) is dict for k in ("address_book", "metadata")),
        "Неизвестный ответ TON Center",
    )
    rows = obj.get("transactions")
    _need(
        type(rows) is list and 0 < len(rows) < idx.LIMIT,
        "Пустая или предельная страница",
    )
    key = account or idx.address(rows[0]["account"])
    ordered = idx.chain(rows, key)
    _need(
        len({idx.hexhash(t["hash"]) for t in ordered}) == len(rows), "Повтор транзакции"
    )
    seen = set()
    for tx in ordered:
        _envelope(tx, idx, seen)
    return ordered


def _envelope(tx, idx, seen):
    """Check fields the reference deliberately tolerates on failed requests."""
    now, lt, d = tx["now"], idx.number(tx["lt"]), tx["description"]
    _need(
        type(now) is int
        and 0 < now < 2**32
        and idx.number(tx["prev_trans_lt"]) < lt < 2**64
        and d["type"] == "ord"
        and type(d["aborted"]) is bool
        and d["destroyed"] is False
        and tx["end_status"] == "active"
        and type(tx["out_msgs"]) is list,
        "Некорректная транзакция",
    )
    idx.hexhash(tx["prev_trans_hash"])
    for field in ("account_state_before", "account_state_after"):
        idx.hexhash(tx[field]["hash"])
        code = tx[field].get("code_hash")
        if tx["account"] != idx.FACTORY and code is not None:
            _need(idx.hexhash(code) == idx.MEME_CODE_HASH, "Неизвестный код контракта")
    if tx["account"] != idx.FACTORY:
        expected = "nonexist" if idx.number(tx["prev_trans_lt"]) == 0 else "active"
        _need(tx["orig_status"] == expected, "Неверное начальное состояние")
    for key, code in (("compute_ph", "exit_code"), ("action", "result_code")):
        phase = d.get(key)
        if phase is not None:
            if key == "compute_ph":
                _need(type(phase["skipped"]) is bool, "Неоднозначный статус вычислений")
                if phase["skipped"]:
                    _need(
                        d["aborted"] and phase.get("success") is not True,
                        "Пропущенные вычисления",
                    )
                    continue
            _need(
                type(phase["success"]) is bool and type(phase[code]) is int,
                "Неоднозначный статус транзакции",
            )
    if d["aborted"]:
        _need(
            (d.get("action") or {}).get("success") is not True, "Противоречивый отказ"
        )
    else:
        _need(idx.successful(tx), "Не подтверждено исполнение транзакции")
        count = d["action"]["msgs_created"]
        _need(
            type(count) is int and count == len(tx["out_msgs"]),
            "Потеряны исходящие сообщения",
        )
    for i, msg in enumerate([tx["in_msg"], *tx["out_msgs"]]):
        op = idx.opcode(msg)
        # A self-transfer may appear once in each direction.
        key = (i == 0, idx.hexhash(msg["hash"]))
        _need(key not in seen, "Повтор сообщения")
        seen.add(key)
        src, dst = idx.address(msg["source"]), msg["destination"]
        if dst is not None:
            idx.address(dst)
        created, sent_lt = idx.number(msg["created_at"]), idx.number(msg["created_lt"])
        if i:
            _need(
                src == tx["account"] and created == now and sent_lt > lt,
                "Некорректное исходящее сообщение",
            )
        else:
            _need(
                dst == tx["account"] and 0 < created <= now and 0 < sent_lt < lt,
                "Некорректное входящее сообщение",
            )
        _need(
            (msg["bounced"] is None if dst is None else type(msg["bounced"]) is bool)
            and (op not in (idx.BUY_EVENT, idx.SELL_EVENT) or (i and dst is None)),
            "Неоднозначный тип сообщения",
        )
        body = idx.checked_cell(msg["message_content"]).begin_parse()
        actual = body.load_uint(32) if body.remaining_bits >= 32 else None
        _need(op == actual, "Код операции не совпадает с телом")
        if msg.get("init_state") is not None:
            idx.checked_cell(msg["init_state"])


def _window(f, t0, issued):
    _need(
        f <= t0 < f + 60
        and issued <= t0 * 10**9
        and (t0 + 15) * 10**9 <= time.time_ns(),
        "Недопустимое время запуска или окна",
    )


def _levels(pair, rows, model, first):
    """Use the published prefix, curve, request counters and calibration."""
    idx = first.probe.feed.idx
    t0 = rows[0]["now"]
    payload, ids = first.closed_prefix(pair, rows, t0)
    records = [idx.transaction(row, t0) for row in rows]
    for i, (row, record) in enumerate(zip(rows, records, strict=True)):
        op = idx.opcode(row["in_msg"])
        if op in (idx.INIT_MEME, idx.BUY_REQUEST, idx.SELL_REQUEST):
            _need(
                record["terms"] == "decoded" and (op == idx.INIT_MEME) == (i == 0),
                "Неподтверждённые условия заявки",
            )
    launch = payload["launch"]
    flags = levels.pair.counters(rows, t0, launch["account"], ids)
    n, b = levels.first_limits(records, launch["request_sender"])
    origin = prefix.forecast(payload, model["base"]["base"])
    request = levels.pair.response(
        origin, sha256(encode(ids)).hexdigest(), flags, model["base"]
    )
    answer = levels.response(request, n, b, model)
    _need(
        answer["t0"] == t0
        and answer["prefix_sha256"] == sha256(encode(payload)).hexdigest()
        and answer["chain_sha256"] == sha256(encode(ids)).hexdigest(),
        "Изменились входы Levels",
    )
    return answer, payload


def _risk(parent, payload, model):
    """Adapt the shared Levels result to the released Risk pack and frequency."""
    _need(
        parent["levels"] == model["parent"]
        and parent["t0"] * 10**9 >= model["issued_ns"]
        and parent["clock_seconds"] == [15, 20, 80]
        and all(parent[k] is v for k, v in levels.SAFE.items()),
        "Несовместимый выпуск Risk",
    )
    _, launch, events = prefix.sf.closed(payload)
    weights = model["base"]["base"]["base"]["weights"]
    markets = prefix.markets(prefix.quotes.project(launch, events), weights)
    refs = {s: values[0] for s, values in markets.items()}
    profiles = risk.pack(parent["profiles"], refs, model["counts"])
    stakes = [s for s in prefix.STAKES if profiles[s]["status"] == "ok"]
    if stakes:
        extra = risk.smooth.forecast(
            [profiles[s]["raw"] for s in stakes], *model["counts"]
        )
        for s, q in zip(stakes, extra["historical"], strict=True):
            _need(q[-1] == profiles[s]["conditional"][-1], "Изменена вероятность +20%")
            profiles[s]["frequency"] = q
    for row in profiles.values():
        row.setdefault("frequency", None)
    return {
        "schema": risk.MODE,
        "model": model["id"],
        "events": list(risk.EVENTS),
        **{
            k: parent[k]
            for k in (
                "t0",
                "token_sha256",
                "chain_sha256",
                "prefix_sha256",
                "clock_seconds",
                "training_age_seconds",
            )
        },
        "levels_sha256": sha256(encode(parent)).hexdigest(),
        "profiles": profiles,
        **risk.SAFE,
    }


def load():
    """Verify both releases once. Each call rereads and validates both local files."""
    from tonml import lab_first15_probe as first

    feed = first.probe.feed
    r, h = panel.release.load(RISK), horizon.load(HORIZON)
    _need(
        r["base"] == h["base"]
        and r["parent"] == h["parent"] == h["base"]["id"]
        and h["id"] == clocks.RELEASE == HORIZON
        and r["id"] == RISK,
        "Разные версии Levels",
    )
    issued = max(h["issued_ns"], r["issued_ns"])

    def predict(factory, prefix_file, expected=None):
        try:
            pages = [
                _bytes(path, first.probe.MAX_BODY) for path in (factory, prefix_file)
            ]
            pins = tuple(sha256(blob).hexdigest() for blob in pages)
            _need(
                expected is None or tuple(expected) == pins,
                "Контрольные суммы файлов не совпали",
            )
            factory_rows = _page(pages[0], feed.idx, feed.FACTORY)
            rows = _page(pages[1], feed.idx)
            pair = feed.factory_candidates(factory_rows).get(rows[0]["account"])
            _need(pair is not None, "Запуск отсутствует в Factory")
            f, t0 = pair[0]["factory_tx"]["chain_utc"], rows[0]["now"]
            _window(f, t0, issued)
            base, payload = _levels(pair, rows, h["base"], first)
            clocks_result, risk_result = (
                horizon.project(base, h),
                _risk(base, payload, r),
            )
            _need(
                clocks_result["levels_sha256"] == risk_result["levels_sha256"],
                "Разные входы моделей",
            )
            return {
                "schema": "ton-verified-local-v1",
                "source": "local_files",
                "files_sha256": {"factory": pins[0], "prefix": pins[1]},
                "matched_expected_sha256": expected is not None,
                "timeliness_verified": False,
                "input_completeness_verified": False,
                "source_authenticated": False,
                **horizon.SAFE,
                "risk": risk_result,
                "horizon": clocks_result,
            }
        except Reject:
            raise
        except OSError:
            raise Reject("Не удалось прочитать обычный локальный файл") from None
        except Exception:  # noqa: BLE001
            # Third-party decoders can raise arbitrary exceptions containing input bytes.
            raise Reject(
                "Не пройдена проверка формата, цепочки, сообщений или расчёта"
            ) from None

    return predict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--files", required=True, nargs=2, metavar=("FACTORY", "PREFIX")
    )
    parser.add_argument(
        "--expect", nargs=2, metavar=("FACTORY_SHA256", "PREFIX_SHA256")
    )
    parser.add_argument("--json", action="store_true")
    opts = parser.parse_args(argv)
    try:
        result = load()(*opts.files, expected=opts.expect)
        if opts.json:
            out = encode(result).decode("utf-8")
        else:
            out = (
                "\n\n".join(
                    (
                        "Локальный расчёт. Источник, время получения и полнота не подтверждены. Сделки отключены.\n"
                        + (
                            "Обе суммы SHA-256 совпали."
                            if opts.expect
                            else "Внешние SHA-256 не заданы."
                        ),
                        clocks.human(result["horizon"], "Расчёт по файлам"),
                        panel.human(result["risk"]),
                    )
                )
                + "\n"
            )
    except Reject as exc:
        print("Отказ.", exc, file=sys.stderr)
        return 2
    except ImportError:
        print("Проверьте комплект TON-Clocks, numpy и pytoniq-core.", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        print(
            "Отказ. Не удалось проверить выпуски или сформировать ответ.",
            file=sys.stderr,
        )
        return 2
    print(out, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
