"""Public offline model API. JSON weights only, no pickle, remote I/O or order handlers."""

from __future__ import annotations

from model.engine.baseline import issuers as issuer
from model.engine.baseline import scoring as core
from model.engine.common.artifacts import read, require

DECISION = "a7e754cf60676d4e6b606f06c7e913cc68fcdf4f97ba852283dee2969772a6ac"
MODEL = "66f6f768df39ef0d62fae8a04f197a5e4a6e0da03fef8a0b30583088962275ee"
SNAPSHOT = "90ffa338519bce182eae629fa5443f0b189bb75ba7f5ebdcddb86875de141ba9"
EXAMPLES = core.RUNTIME / "examples"
Reject = core.Reject


def selection():
    result = read(core.RUNTIME / "decision.json", DECISION)
    require(
        result["model"] == MODEL == result["files"]["model.json"]
        and result["choice"] == "levels"
        and not result["execution_allowed"]
        and result["levels"] == core.resilient.PUBLISHED
        and result["risk_release"] == core.local.RISK
        and result["delay_release"] == core.resilient.RELEASE,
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
