"""One-call deduplication for multiple independent files. No cross-request cache."""

from __future__ import annotations

from hashlib import sha256

from model.engine.baseline import scoring as core
from model.engine.baseline import stress


def _key(view):
    pins = view["files_sha256"]
    return pins["factory"], pins["prefix"]


def _repeat(adapter, seen, factory, prefix, expected=None):
    """Read *both* files again. Reuse only a successfully decoded identical pair."""
    limit = adapter[1].probe.MAX_BODY
    key = tuple(
        sha256(core.local._bytes(f, limit)).hexdigest() for f in (factory, prefix)
    )
    core.local._need(
        expected is None
        or (
            type(expected) in (list, tuple)
            and len(expected) == 2
            and all(type(value) is str for value in expected)
            and tuple(expected) == key
        ),
        "Контрольные суммы файлов не совпали",
    )
    if key not in seen:
        # The regular reader checks the same hashes if a file changed between these reads.
        seen[key] = core.parse_pair(adapter, factory, prefix, key)
    return {**seen[key], "matched_expected_sha256": expected is not None}


def group(predictor, inputs):
    core.local._need(
        type(inputs) in (tuple, list)
        and 2 <= len(inputs) <= 3
        and all(type(v) in (list, tuple) and len(v) in (2, 3) for v in inputs),
        "Ожидается два или три чтения",
    )
    if predictor._adapter is None:
        predictor._adapter = core.adapter()
    try:
        first = core.parse_pair(predictor._adapter, *inputs[0])
        seen = {_key(first): first}
        views = [first, *(_repeat(predictor._adapter, seen, *r) for r in inputs[1:])]
        if len(seen) == 1:
            score = core._score(predictor._model, first)
            rows = [
                {**score, "matched_expected_sha256": v["matched_expected_sha256"]}
                for v in views
            ]
        else:
            rows = stress._score_views(predictor._model, views)
        return predictor._finish(rows, views, "local_files")
    except core.Reject:
        raise
    except Exception:  # noqa: BLE001 - input errors must not leak page contents
        raise core.Reject("Вход или вычисление не прошли проверку") from None
