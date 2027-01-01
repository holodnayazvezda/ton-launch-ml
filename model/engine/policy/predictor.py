"""Combine the baseline and forest forecasts using the enabled outputs only."""

from __future__ import annotations

import time

from model.engine.baseline import consistency
from model.engine.baseline import payouts as release
from model.engine.common.artifacts import ROOT, digest, read, require
from model.engine.policy import blend as combine
from model.engine.policy import forest
from model.engine.policy import selection as kernel
from model.engine.pricing import execution as market

HOME = forest.ROOT / "runtime"
FOREST_PIN = "40865aee9f68fb2dc9e18190382b59b43decbbf4db7c1b712e16fa417dad8e34"


def offer(profiles, old, pred, methods):
    """Select the four stake profiles from interleaved forest outputs."""
    results = {}
    for stake_index, key in enumerate(market.KEYS):
        size = int(key)
        baseline = old[key]
        if baseline is None:
            require(profiles[key]["status"] != "ok", "Open profile omitted")
            results[key] = None
            continue
        event_probabilities = [
            profiles[key]["events"][event] for event in release.core.EVENTS
        ]
        previous = (
            baseline["expected_capped_roi"],
            baseline["p_stressed_loss20"],
            event_probabilities[5] + event_probabilities[6],
            event_probabilities[0],
        )
        forest_outputs = pred[stake_index::4]
        roi, risk, gain, miss = combine.predict(size, previous, forest_outputs, methods)
        lower_bound, upper_bound = consistency.limits(roi, risk, size)
        results[key] = {
            "stake_nanoton": size,
            "expected_capped_roi": roi,
            "p_stressed_loss20": risk,
            "expected_capped_pnl_ton": roi * size / market.TON,
            "p_nominal_up20": gain,
            "p_nominal_miss": miss,
            "coherent": lower_bound <= upper_bound,
            "roi_change_vs_v2": roi - previous[0],
            "risk_change_vs_v2": risk - previous[1],
        }
    return results, kernel.decision(results)


def load_config():
    from model.engine.common.manifest import POLICY_BUNDLE as BUNDLE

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
    for name, expected_digest in config["source"].items():
        source_path = ROOT / name
        require(
            source_path.resolve() == source_path
            and source_path.is_relative_to(ROOT)
            and digest(source_path) == expected_digest,
            "A verified module changed",
        )
    selection = read(forest.ROOT / "selection.json", forest.SELECTED)
    report = read(forest.ROOT / "enabled.json", config["audit"])
    require(
        config["enabled"]
        == report["enabled"]
        == [
            output_name
            for output_name in combine.NAMES
            if report["scores"][output_name]["passed"]
        ],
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
            forest_outputs = forest.evaluate(
                self._forests, self._peer_state, self._roles, views[0]
            )
            by_size, policy = offer(
                result["profiles"],
                result["v2"]["by_nanoton"],
                forest_outputs,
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
