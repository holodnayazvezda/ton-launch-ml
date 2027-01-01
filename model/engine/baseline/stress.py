"""TON Lite. Same four TON Final profiles plus a separate experimental loss forecast."""

from __future__ import annotations

from model.engine.baseline import losses as risk
from model.engine.baseline import predictor, probabilities
from model.engine.baseline import scoring as core
from model.engine.baseline import trees as forest
from model.engine.common.artifacts import DATA, digest, encode, read, require

FOLDER = DATA / "stress"
TREE = "a1ff58198a23f85f30cbea40a9e3711b319412d76c7ad8b35bec1d23baaefd8d"
Reject = predictor.Reject


def load_forest():
    model = read(FOLDER / "tree.json", TREE)
    require(
        model["base"] == predictor.MODEL
        and model["history"]["passed"] is True
        and not model["execution_allowed"]
        and model["cut"] == 1798502400
        and model["predict"] == digest(forest.__file__)
        and model["stress"] == digest(risk.__file__)
        and model["flow"] == digest(probabilities.__file__)
        and tuple(map(int, core.KEYS)) == probabilities.SIZES,
        "Auxiliary weights or features changed",
    )
    return model


def estimate(px, profiles, trees):
    """Return the additional marginal only. Closed stakes never receive a number."""
    state = risk.positions(px)
    flow = probabilities.features(px)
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


class Predictor(predictor.Predictor):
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
