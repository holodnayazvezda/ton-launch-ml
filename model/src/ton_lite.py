"""TON Lite. Same four TON Final profiles plus a separate experimental loss forecast."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import ton_final as cli
import ton_final_core as core
import ton_final_math as fm
import ton_final_runtime as rt
import ton_lite_forest as forest
import ton_lite_risk as risk
from tonml.core import DATA, digest, encode, read, require

FOLDER = DATA / "ton_fleet/lite_20261230"
TREE = "813ecfb4d396a3ad6048eb40c582a4c28cbb40b4fdff03830634a3e67c1831cb"
Reject = rt.Reject


def load_forest():
    model = read(FOLDER / "tree.json", TREE)
    require(
        model["base"] == rt.MODEL
        and model["history"]["passed"] is True
        and not model["execution_allowed"]
        and model["cut"] == 1798502400
        and model["predict"] == digest(forest.__file__)
        and model["stress"] == digest(risk.__file__)
        and model["flow"] == digest(fm.__file__)
        and tuple(map(int, core.KEYS)) == fm.SIZES,
        "Auxiliary weights or features changed",
    )
    return model


def estimate(px, profiles, trees):
    """Return the additional marginal only. Closed stakes never receive a number."""
    state = risk.positions(px)
    flow = fm.features(px)
    result = {}
    for j, k in enumerate(core.KEYS):
        row = profiles[k]
        result[k] = None
        if row["status"] == "ok":
            v = [row["events"][e] for e in core.EVENTS]
            x = forest.feature(state, j, v, flow)
            result[k] = forest.score(v, x, trees)[2]
    return result


def _score_views(model, views):
    if len(views) == 1:
        return [core._score(model, views[0])]
    seen = {}
    rows = []
    for v in views:
        # Keep only this call's validated model inputs. Include order and failed requests.
        key = encode([v["prefix"], v["records"], v["flags"]])
        if key not in seen:
            seen[key] = core._score(model, v)
        rows.append(
            {
                **seen[key],
                "files_sha256": v["files_sha256"],
                "matched_expected_sha256": v["matched_expected_sha256"],
            }
        )
    return rows


class Predictor(rt.Predictor):
    """Use one instance per worker. Preload the local reader before latency-sensitive calls."""

    def __init__(self, *, experimental=False, issuer_history=True, preload=False):
        super().__init__(issuer_history=issuer_history)
        self._tree = load_forest() if experimental else None
        if preload:
            self._adapter = core.adapter()

    def _finish(self, rows, views, source):
        reply = super()._finish(rows, views, source)
        if self._tree is not None and reply["profiles"] is not None:
            require(reply["t0"] >= self._tree["cut"], "Before training cutoff")
            values = estimate(
                views[0]["prefix"], reply["profiles"], self._tree["forest"]
            )
            reply["experimental_loss20"] = {
                "sha256": TREE,
                "cutoff_utc": self._tree["cut"],
                "event": core.EVENTS[2],
                "by_nanoton": values,
                "execution_allowed": False,
                "trading_signal": False,
                "validated_on_unseen_period": False,
            }
        return reply

    def __call__(self, inputs):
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
            return self._finish(_score_views(self._model, views), views, "local_files")
        except Reject:
            raise
        except Exception:  # noqa: BLE001 - never expose private page content
            raise Reject("Вход или вычисление не прошли проверку") from None


def load(*, experimental=False, issuer_history=True, preload=False):
    return Predictor(
        experimental=experimental, issuer_history=issuer_history, preload=preload
    )


def human(row):
    yield from cli.human(row)
    if "experimental_loss20" in row:
        yield "  Дополнительная оценка риска убытка ≥20% по суммам в TON"
        values = row["experimental_loss20"]["by_nanoton"]
        yield "  " + "   ".join(
            f"{int(k) / 1e9:g} → {values[k]:.2%}"
            for k in core.KEYS
            if values[k] is not None
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="TON Lite • локальный расчёт без заявок", allow_abbrev=False
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="архивные примеры")
    modes.add_argument(
        "--demo-raw", action="store_true", help="разобрать исходные страницы"
    )
    modes.add_argument(
        "--check-raw", action="store_true", help="проверить файлы и расчёты"
    )
    modes.add_argument(
        "--files", action="append", nargs=2, type=Path, metavar=("FACTORY", "PREFIX")
    )
    modes.add_argument("--batch", type=Path, help="путь к заданиям JSONL")
    modes.add_argument(
        "--stdin", action="store_true", help="читать задания JSONL непрерывно"
    )
    parser.add_argument(
        "--expect", action="append", nargs=2, metavar=("SHA_FACTORY", "SHA_PREFIX")
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--risk",
        action="store_true",
        help="добавить экспериментальную оценку убытка ≥20%",
    )
    opts = parser.parse_args(argv)
    if opts.expect and len(opts.expect) != len(opts.files or []):
        parser.error("Нужна одна пара --expect на каждую пару --files")
    try:
        predict = load(
            experimental=opts.risk, preload=bool(opts.stdin or opts.batch or opts.files)
        )
        if opts.check_raw:
            cli.data_line(
                {
                    **predict.check(raw=True),
                    "experimental_sha256": TREE if opts.risk else None,
                }
            )
            return 0
        if opts.batch or opts.stdin:
            return cli._batch(opts, predict)
        if opts.files:
            pairs = [
                (*pair, opts.expect[i] if opts.expect else None)
                for i, pair in enumerate(opts.files)
            ]
            results = [predict(pairs)]
        else:
            results = predict.demo(raw=opts.demo_raw)
        for result in results:
            if opts.json:
                cli.data_line(result)
            else:
                print(*human(result), sep="\n")
        if not opts.json:
            print(
                "Расчёт по первым 15 секундам. Вероятности условны. Заявки отключены."
            )
        return 3 if opts.files and results[0]["status"] == "conflict" else 0
    except (
        Reject,
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        ImportError,
        ArithmeticError,
        TypeError,
        IndexError,
    ) as exc:
        reason = (
            str(exc)
            if isinstance(exc, Reject)
            else "Проверьте версию модели и локальные файлы."
        )
        print("Ошибка.", reason, file=sys.stderr)
        return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
