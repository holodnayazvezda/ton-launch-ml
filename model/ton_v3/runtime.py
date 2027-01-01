"""V2-compatible launch inference with a conservative head-by-head release switch."""

from __future__ import annotations

import math
import time

from ton_v2 import consistency, journal, kernel, market, release
from tonml.core import ROOT, digest, read, require

from . import combine, forest

HOME = forest.ROOT / "runtime"
FOREST_PIN = "619b55ef8db4ab0c7df0b285df72835c0ee6e631a64584c22357575ce29502c6"


def offer(profiles, old, pred, methods):
    results = {}
    for j, key in enumerate(market.KEYS):
        size = int(key)
        p = old[key]
        if p is None:
            require(profiles[key]["status"] != "ok", "Open profile omitted")
            results[key] = None
            continue
        law = [profiles[key]["events"][k] for k in release.core.EVENTS]
        previous = (
            p["expected_capped_roi"],
            p["p_stressed_loss20"],
            law[5] + law[6],
            law[0],
        )
        tree = pred[j::4]
        roi, risk, gain, miss = combine.predict(size, previous, tree, methods)
        a, b = consistency.limits(roi, risk, size)
        results[key] = {
            "stake_nanoton": size,
            "expected_capped_roi": roi,
            "p_stressed_loss20": risk,
            "expected_capped_pnl_ton": roi * size / market.TON,
            "p_nominal_up20": gain,
            "p_nominal_miss": miss,
            "coherent": a <= b,
            "roi_change_vs_v2": roi - previous[0],
            "risk_change_vs_v2": risk - previous[1],
        }
    return results, kernel.decision(results)


def load_config():
    from .pins import BUNDLE

    require(HOME.resolve() == HOME, "Invalid runtime path")
    config = read(HOME / "bundle.json", BUNDLE)
    require(
        config["v2"] == release.BUNDLE
        and config["forest"] == FOREST_PIN
        and config["selection"] == forest.SELECTED
        and not config["execution_allowed"]
        and not config["live_validated"]
        and config["cutoff"] == kernel.CUTOFF
        and kernel.CUTOFF * 10**9 < config["issued_ns"] <= time.time_ns(),
        "Invalid bundle",
    )
    for name, pin in config["source"].items():
        file = ROOT / name
        require(
            file.resolve() == file
            and file.is_relative_to(ROOT)
            and digest(file) == pin,
            "A verified module changed",
        )
    selection = read(forest.ROOT / "selection.json", forest.SELECTED)
    report = read(forest.ROOT / "audit/development.json", config["audit"])
    require(
        config["enabled"]
        == report["enabled"]
        == [h for h in combine.NAMES if report["scores"][h]["passed"]],
        "Promotion mismatch",
    )
    for name, method in zip(combine.NAMES, config["methods"], strict=True):
        require(
            method
            == {
                "weight": selection["heads"][name] if name in config["enabled"] else 0.0
            },
            "Inconsistent head selection",
        )
    return config, BUNDLE


class Predictor(release.Predictor):
    """Keep the original V2 estimates available in row['v2'] for direct comparison."""

    def __init__(self, *, preload=False):
        super().__init__(preload=preload)
        self.v3_config, self.v3_hash = load_config()
        self._forests, self._peer_state = forest.load(HOME / "forest.json", FOREST_PIN)

    def _finish(self, rows, views, source):
        result = super()._finish(rows, views, source)
        by_size = None
        policy = {"state": "abstain", "reason": "conflict", "stake_nanoton": None}
        if result["profiles"] is not None:
            y = forest.evaluate(self._forests, self._peer_state, self._roles, views[0])
            by_size, policy = offer(
                result["profiles"],
                result["v2"]["by_nanoton"],
                y,
                self.v3_config["methods"],
            )
        result["v3"] = {
            "schema": "ton-v3-simulator-1",
            "sha256": self.v3_hash,
            "cutoff": kernel.CUTOFF,
            "issued_ns": self.v3_config["issued_ns"],
            "weights_precede_launch": result["t0"] * 10**9
            >= self.v3_config["issued_ns"],
            "enabled": list(self.v3_config["enabled"]),
            "policy": policy,
            "by_nanoton": by_size,
            "execution_allowed": False,
            "trading_signal": False,
            "live_validated": False,
        }
        return result


def timed(predict, readings):
    return timeout(journal.timed(predict, readings))


def timeout(row):
    require(
        row["execution_allowed"] is False
        and row["v3"]["execution_allowed"] is False
        and row["over_budget"] == (row["local_inference_ns"] > 40_000_000),
        "Incorrect execution state",
    )
    if row["over_budget"]:
        return {
            **row,
            "v3": {
                **row["v3"],
                "policy": {
                    "state": "abstain",
                    "reason": "local_timeout",
                    "stake_nanoton": None,
                },
            },
        }
    return row


class Session:
    """Public warmed API; always include the deadline check for user inputs."""

    def __init__(self):
        self._model = Predictor(preload=True)

    def __call__(self, readings):
        return timed(self._model, readings)

    def one(self, factory, prefix, expected=None):
        return self([(factory, prefix, expected)])

    def check(self, *, raw=False):
        info = self._model.check(raw=raw)
        demos = self._model.demo()
        checked = 0
        for item in demos:
            if item["status"] == "conflict":
                require(
                    item["v3"]["by_nanoton"] is None
                    and item["v3"]["policy"]["state"] == "abstain",
                    "Unresolved conflict",
                )
            else:
                for key, p in item["v3"]["by_nanoton"].items():
                    if p is None:
                        continue
                    require(
                        p["stake_nanoton"] == int(key)
                        and all(
                            0.0 < p[h] < 1.0
                            for h in (
                                "p_stressed_loss20",
                                "p_nominal_miss",
                                "p_nominal_up20",
                            )
                        )
                        and math.isfinite(p["expected_capped_roi"]),
                        "Invalid prediction",
                    )
                    checked += 1
        require(checked == 12, "Unexpected demo count")
        return {
            **info,
            "v3": self._model.v3_hash,
            "profiles_v3": checked,
            "enabled": self._model.v3_config["enabled"],
        }


def load():
    return Session()
