"""Local JSONL input, one launch per line. A failed line must never produce a partial prediction."""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path

from ton_final_core import Reject, local

LIMIT = 16384


def _object(pairs):
    result = {}
    for k, v in pairs:
        local._need(k not in result, "Повтор поля JSON")
        result[k] = v
    return result


def _resolve(parent, text):
    local._need(
        type(text) is str
        and 0 < len(text) <= 1024
        and all(ord(c) >= 32 for c in text)
        and "\\" not in text
        and ":" not in text,
        "Недопустимый путь к странице",
    )
    path = Path(text)
    local._need(
        path.parts
        and not path.is_absolute()
        and ".." not in path.parts
        and str(path) == text,
        "Страницы должны лежать внутри каталога задания",
    )
    full = parent / path
    local._need(
        full.resolve(strict=True) == full
        and full.is_relative_to(parent)
        and stat.S_ISREG(full.lstat().st_mode),
        "Путь должен вести к обычному файлу без ссылок",
    )
    return full


def _parse(body, parent):
    local._need(len(body) <= LIMIT, "Превышен размер строки задания")
    doc = json.loads(body.decode("utf-8"), object_pairs_hook=_object)
    local._need(
        type(doc) is dict
        and set(doc) == {"id", "readings"}
        and type(doc["id"]) is str
        and re.fullmatch(r"[\w.\-]{1,80}", doc["id"])
        and type(doc["readings"]) is list
        and 1 <= len(doc["readings"]) <= 3,
        "Нужны идентификатор и от одного до трёх чтений",
    )
    pairs = []
    for r in doc["readings"]:
        local._need(
            type(r) is dict
            and set(r) in ({"factory", "prefix"}, {"factory", "prefix", "sha256"}),
            "Ожидаются factory, prefix и необязательный sha256",
        )
        pins = r.get("sha256")
        local._need(
            "sha256" not in r or type(pins) is list and len(pins) == 2,
            "Ожидаются две контрольные суммы",
        )
        pairs.append(
            (_resolve(parent, r["factory"]), _resolve(parent, r["prefix"]), pins)
        )
    local._need(
        len({p[2] is not None for p in pairs}) == 1,
        "Контрольные суммы нужны для всех пар",
    )
    return doc["id"], pairs


def stream(predict, source, root):
    """Consume bounded binary lines. Never leak malformed JSON or a file name."""
    parent = Path(root).resolve(strict=True)
    line = 0
    while part := source.readline(LIMIT + 1):
        line += 1
        if len(part) > LIMIT:
            while part and not part.endswith(b"\n"):
                part = source.readline(LIMIT + 1)
            yield {
                "line": line,
                "id": None,
                "status": "invalid",
                "error": "Превышен размер строки задания",
                "execution_allowed": False,
                "profiles": None,
            }
            continue
        if not part.strip():
            continue
        identifier = None
        try:
            identifier, pairs = _parse(part, parent)
            answer = predict(pairs)
        except Reject as e:
            answer = {
                "execution_allowed": False,
                "status": "invalid",
                "error": str(e),
                "profiles": None,
            }
        except (OSError, ValueError, TypeError, RecursionError, RuntimeError):
            answer = {
                "execution_allowed": False,
                "status": "invalid",
                "error": "Не удалось прочитать задание или указанные файлы",
                "profiles": None,
            }
        yield {"id": identifier, "line": line, **answer}
