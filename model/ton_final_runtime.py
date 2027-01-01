"""Public offline model API. JSON weights only, no pickle, remote I/O or order handlers."""

from __future__ import annotations

import math

import ton_final_core as core
import ton_final_issuer as issuer
from tonml.core import digest, read, require

DECISION = "1bf56cc94cc5d95a26facab9d0df02d438add3819639fcbdfe130f916326c4fe"
MODEL = "b3fcfc4bd6bbb874f0dc46675accd353925ac27b6a23eaa6366057d07da64c46"
SNAPSHOT = "2ff988737023e6236e8fc3442b336a6c5831202646adea89f93ba3ffac669756"
EXAMPLES = core.RUNTIME / "examples"
Reject = core.Reject


def selection():
    result = read(core.RUNTIME / "decision.json", DECISION)
    require(
        result["model"] == MODEL == result["files"]["model.json"]
        and result["choice"] == "levels"
        and not result["execution_allowed"]
        and result["levels"] == core.published.PUBLISHED
        and result["risk_release"] == core.local.RISK
        and result["delay_release"] == core.published.RELEASE,
        "Неверный выпуск",
    )
    return result


def read_counts():
    counts = read(core.RUNTIME / "history_by_issuer.json", SNAPSHOT)
    require(
        counts["schema"] == "ton-descriptive-prior-counts-v1"
        and counts["qualified"] is False
        and counts["execution_allowed"] is False
        and tuple(counts["stakes"]) == core.KEYS
        and counts["cutoff"] == counts["issued_ns"] // core.NS
        and counts["latest_launch_exclusive"] <= counts["cutoff"]
        and all(
            0 <= r[0] <= counts["cutoff"] and not any(r[1]) and 0 <= r[2] <= r[3] < 16
            for group in counts["by_author"].values()
            for r in group
        ),
        "Некорректное состояние истории создателей",
    )
    return counts


def _groups(rows):
    require(len(rows) == 12, "Неполный пример")
    return [rows[i : i + 3] for i in range(0, len(rows), 3)]


def examples():
    result = selection()
    return read(
        EXAMPLES / "observations.json", result["files"]["examples/observations.json"]
    )


def example_pairs():
    rows = []
    for n, doc in enumerate(examples(), 1):
        pins = doc["files_sha256"]
        rows.append(
            (
                EXAMPLES / f"{n:02}-factory.bin",
                EXAMPLES / f"{n:02}-prefix.bin",
                (pins["factory"], pins["prefix"]),
            )
        )
    return _groups(rows)


def _agree(a, b):
    if type(b) is dict:
        require(type(a) is dict and a.keys() == b.keys(), "Поля ответа изменились")
        for k, x in b.items():
            _agree(a[k], x)
    elif type(b) is float:
        require(
            type(a) is float and math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-14),
            "Ошибка расчёта вероятности",
        )
    else:
        require(type(a) is type(b) and a == b, "Не совпал контрольный ответ")


class Predictor:
    """Read-only state for repeated observations. Construct once per Python process."""

    def __init__(self, *, issuer_history=True):
        selection()
        self._model = core.checked_model(read(core.RUNTIME / "model.json", MODEL))
        self._counts = read_counts() if issuer_history else None
        self._adapter = None

    def _finish(self, rows, views, source):
        result = core.combine(rows, MODEL, source=source)
        if result["profiles"] is not None:
            launch = views[0]["prefix"]["launch"]
            require(
                issuer.identity(launch["account"]) == result["token_sha256"],
                "Token identity",
            )
            if self._counts is not None:
                context = issuer.context(
                    self._counts,
                    launch["request_sender"],
                    result["t0"],
                    result["profiles"],
                    core.EVENTS,
                )
                context["last_archive_end_exclusive"] = self._counts[
                    "latest_launch_exclusive"
                ]
                context["exhaustive"] = False
                result["issuer_history"] = context
        return result

    def __call__(self, inputs):
        """Score one to three (Factory path, prefix path[, SHA-256 pair]) readings of one launch."""
        core.local._need(
            type(inputs) in (list, tuple)
            and 1 <= len(inputs) <= 3
            and all(type(a) in (list, tuple) and 2 <= len(a) <= 3 for a in inputs),
            "Нужно от одного до трёх чтений с двумя файлами на чтение",
        )
        if self._adapter is None:
            self._adapter = core.adapter()
        try:
            views = [core.parse_pair(self._adapter, *args) for args in inputs]
            return self._finish(
                [core._score(self._model, v) for v in views], views, "local_files"
            )
        except Reject:
            raise
        except Exception:  # noqa: BLE001 - do not echo data from files into logs
            raise Reject("Вход или вычисление не прошли проверку") from None

    def one(self, factory, prefix, expected=None):
        return self([(factory, prefix, expected)])

    def demo(self, *, raw=False):
        if raw:
            return [self(pair) for pair in example_pairs()]
        return [
            self._finish(
                [core._score(self._model, v) for v in group], group, "archived_example"
            )
            for group in _groups(examples())
        ]

    def check(self, *, raw=False):
        """Recompute all example forecasts against the earlier serving code and frozen controls."""
        doc = selection()
        for path, h in doc["files"].items():
            p = core.RUNTIME / path
            require(p.resolve() == p and digest(p) == h, "Изменены входы или параметры")
        reference = read(
            EXAMPLES / "reference.json", doc["files"]["examples/reference.json"]
        )
        answers = self.demo()
        for score, expected in zip(answers, reference, strict=True):
            _agree({k: score[k] for k in expected}, expected)
        groups = _groups(examples())
        for group in groups:
            for view in group:
                item = core._score(self._model, view)
                require(
                    item == core._score(self._model, view, heads_fn=core._heads),
                    "Расчёты исходной и ускоренной версий различаются",
                )
        if raw:
            loaded = core.adapter()
            for observations, pairs in zip(groups, example_pairs(), strict=True):
                for v, args in zip(observations, pairs, strict=True):
                    decoded = core.parse_pair(loaded, *args)
                    require(
                        core._score(self._model, v)
                        == core._score(self._model, decoded),
                        "Не совпали архив и исходные страницы",
                    )
            for before, after in zip(answers, self.demo(raw=True), strict=True):
                require(
                    {**before, "source": "local_files"} == after,
                    "Различие после проверки исходных страниц",
                )
        return {
            "ok": True,
            "model_sha256": MODEL,
            "observations": 12,
            "profiles_compared": 48,
            "launches": len(answers),
            "consistent": sum(r["status"] == "consistent" for r in answers),
            "conflicts_suppressed": sum(
                r["status"] == "conflict" and r["profiles"] is None for r in answers
            ),
            "raw_pages_replayed": raw,
            "execution_allowed": False,
            "network_requests": 0,
        }


def load(*, issuer_history=True):
    return Predictor(issuer_history=issuer_history)
