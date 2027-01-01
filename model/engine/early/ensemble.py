"""Private, read-only V3+ adapter. No fitting libraries, RPC client or wallet."""

from __future__ import annotations

import math
import time
from pathlib import Path

from model.engine.baseline import consistency
from model.engine.baseline import payouts as release
from model.engine.baseline import timing as journal
from model.engine.common import identifiers as sources
from model.engine.common import manifest
from model.engine.common.artifacts import DATA, digest, read, require
from model.engine.common.identifiers import HOME
from model.engine.early import calibration as adjust
from model.engine.features import order_flow as flow
from model.engine.features import orders, peers
from model.engine.features import wallets as visible
from model.engine.policy import estimates as parent
from model.engine.policy import forest
from model.engine.policy import predictor as runtime
from model.engine.policy import selection as kernel
from model.engine.pricing import execution as market

LABELS = ("roi", "risk", "gain", "failed", "positive", "robust")
COLUMNS = (
    "expected_capped_roi",
    "p_stressed_loss20",
    "p_nominal_up20",
    "p_nominal_miss",
    "p_stressed_positive",
    "p_robust_up20",
)
RUN = HOME / "runtime"
RECEIPT = RUN / "release.json"
CLOCK = 40_000_000


def sources_map():
    return {
        Path(x).name: digest(x)
        for x in (adjust.__file__, visible.__file__, sources.__file__, __file__)
    }


def configuration():
    from model.engine.common.manifest import EARLY_BUNDLE as BUNDLE

    cfg = read(RECEIPT, BUNDLE)
    plan = read(HOME / "candidate.json", cfg["candidate"])
    audit = read(HOME / "enabled.json", cfg["audit"])
    require(
        cfg["parent"] == manifest.POLICY_BUNDLE
        and cfg["cutoff"] == kernel.CUTOFF
        and kernel.CUTOFF * 10**9
        < plan["created_ns"]
        <= audit["created_ns"]
        <= cfg["issued_ns"]
        <= time.time_ns()
        and cfg["sources"] == sources_map()
        and not cfg["execution_allowed"]
        and not cfg["trading_signal"]
        and not cfg["live_validated"]
        and not audit["execution_allowed"]
        and not plan["execution_allowed"]
        and cfg["candidate"] == audit["candidate"]
        and cfg["design"] == plan["protocol"] == audit["protocol"]
        and audit["enabled"] == [n for n in LABELS if audit["results"][n]["passed"]]
        and cfg["enabled"] == audit["enabled"]
        and cfg["policy_change"] == audit["policy"]["change"]
        and (not cfg["policy_change"] or all(audit["policy"]["gates"].values()))
        and len(cfg["trees"]) <= 2
        and sorted(cfg["trees"]) == sorted(plan["trees"])
        and all(k not in {"control", "eager"} for k in cfg["trees"])
        and set(plan["methods"]) == set(LABELS)
        and cfg["budget_ns"] == CLOCK,
        "Release mismatch",
    )
    return cfg, plan, audit, BUNDLE


def models(cfg):
    raw = forest.load_gz(DATA / "context.json.gz", cfg["context"])
    require(
        raw["through"] == cfg["cutoff"]
        and raw["cooldown"] == visible.COOL
        and raw["state"]["last"] + visible.COOL <= raw["through"]
        and all(
            0 < r[1] < r[0] and r[0] + visible.COOL <= raw["through"]
            for r in raw["book"].values()
        ),
        "Wallet or activation clock",
    )
    trees = {}
    for name, p in cfg["trees"].items():
        model = forest.load_gz(DATA / (name + ".json.gz"), p["sha"])
        require(
            len(model) == 96 and p["view"] not in ("base", "instant"), "Forest width"
        )
        for nodes, leaves in model:
            require(len(leaves) == len(nodes) + 1, "Node count")
            for ix, (feat, split, left, right) in enumerate(nodes):
                require(
                    0 <= feat < p["width"]
                    and math.isfinite(split)
                    and all(
                        -len(leaves) <= j < 0 or ix < j < len(nodes)
                        for j in (left, right)
                    ),
                    "Tree pointer",
                )
            require(
                all(len(r) == 24 and all(map(math.isfinite, r)) for r in leaves),
                "Leaf predictions",
            )
        trees[name] = model
    return raw, trees


def notes(view, requests, roles, activity, wallet):
    px = view["prefix"]
    launch = px["launch"]
    features = px["events"]
    raised = features[-1]["raised_funds_nanoton"] if features else 0
    claim = any(
        r.op == "creator_claim" and r.creator and not r.aborted and not r.filled
        for r in requests
    )
    threshold = launch["parameters"]["raising_funds"]
    return {
        "fee_bps": roles[4],
        "external_buyers": len(roles[2]),
        "issuer_has_prior_launch": bool(activity[0]),
        "issuer_has_origin": bool(wallet[0]),
        "early_creator_claim": claim,
        "goal_reached": raised >= threshold,
        "graduated": any(r["graduated"] for r in features),
        "raised_nanoton": raised,
        "goal_nanoton": threshold,
        "coverage_warning": "unsupported_early_claim"
        if claim
        else "check_curve_state"
        if raised >= threshold
        else None,
    }


def baseline_outputs(record, stake_key):
    item = record["v3"]["by_nanoton"][stake_key]
    if item is None:
        return None
    return tuple(item[a] for a in COLUMNS[:4]) + (
        record["profit_diagnostic"]["p_stressed_positive"][stake_key],
        record["profiles"][stake_key]["events"][release.core.EVENTS[6]],
    )


def profile(values, size):
    require(
        len(values) == 6
        and all(math.isfinite(x) for x in values)
        and all(0 < x < 1 for x in values[1:]),
        "Forecast range",
    )
    lo, hi = consistency.limits(values[0], values[1], size)
    return {
        **dict(zip(COLUMNS, values, strict=True)),
        "stake_nanoton": size,
        "expected_capped_pnl_ton": values[0] * size / market.TON,
        "coherent": lo <= hi,
        # Distinct diagnostic estimates need not form a joint probability law.
        "marginals_consistent": lo <= values[4] <= hi
        and values[5] <= min(values[2], values[4])
        and values[2] + values[3] <= 1
        and values[3] + values[4] <= 1,
    }


class Predictor(parent.Predictor):
    def __init__(self, *, preload=True):
        super().__init__(profit=True, preload=preload)
        self.cfg, self.plan, audit, self.stamp = configuration()
        self.params = read(HOME / "offsets.json", audit["adjustment"])
        self.memory, self.trees = models(self.cfg)

    def geometry(self, view, roles):
        prefix = view["prefix"]
        order_marks = orders.from_view(view)
        common_inputs = market.common(prefix, self._roles)
        base = flow.vector(common_inputs, prefix, order_marks, "intent")
        context = peers.features(self._peer_state, peers.groups(prefix), roles[0])
        activity = visible.repeat_features(self.memory["state"], roles)
        wallet = visible.wallet_features(self.memory["book"], roles)
        burst = visible.burst_features(prefix, order_marks)
        tree_outputs = {}
        for name, tree_spec in self.cfg["trees"].items():
            vector = visible.vector(
                tree_spec["view"], base, context, burst, activity, wallet
            )
            require(
                len(vector) == tree_spec["width"] and all(map(math.isfinite, vector)),
                "Model shape",
            )
            tree_outputs[name] = forest.predict_one(self.trees[name], vector)
        return tree_outputs, notes(view, order_marks[0], roles, activity, wallet)

    def panel(self, activation_utc, view, previous, policy):
        config = self.cfg
        result = {
            "schema": "Uranus-3.1/offline-plus/1",
            "sha256": self.stamp,
            "parent": self.v3_hash,
            "issued_ns": config["issued_ns"],
            "cutoff": config["cutoff"],
            "weights_precede_launch": activation_utc * 10**9 >= config["issued_ns"],
            "enabled": list(config["enabled"]),
            "policy_source": "plus" if config["policy_change"] else "v3",
            "positive_diagnostic_only": True,
            "joint_distribution": False,
            "policy": dict(policy),
            "by_nanoton": None,
            "candidate_by_nanoton": None,
            "diagnostics": None,
            "execution_allowed": False,
            "trading_signal": False,
            "live_validated": False,
        }
        if view is None:
            require(policy["state"] == "abstain", "Invalid closed state")
            return result
        roles = visible.parties(view["prefix"])
        require(
            activation_utc == roles[0] >= config["cutoff"]
            and set(previous) == set(market.KEYS),
            "Wrong launch clock",
        )
        tree_outputs, diagnostics = self.geometry(view, roles)
        revised = {}
        candidate_profiles = {}
        for stake_index, stake_key in enumerate(market.KEYS):
            base_outputs = previous[stake_key]
            if base_outputs is None:
                revised[stake_key] = None
                candidate_profiles[stake_key] = None
                continue
            stake_nanoton = int(stake_key)
            predictions = {
                name: outputs[stake_index::4] for name, outputs in tree_outputs.items()
            }
            for method in ("offset", "context"):
                predictions[method] = adjust.correction(
                    self.params,
                    method,
                    base_outputs,
                    roles[4],
                    stake_index,
                    stake_nanoton,
                )
            proposed = tuple(
                adjust.revise(
                    target_index,
                    base_outputs[target_index],
                    predictions,
                    self.plan["methods"][name],
                    stake_nanoton,
                )
                for target_index, name in enumerate(LABELS)
            )
            final = tuple(
                proposed[target_index]
                if label in config["enabled"]
                else base_outputs[target_index]
                for target_index, label in enumerate(LABELS)
            )
            revised[stake_key] = profile(final, stake_nanoton)
            candidate_profiles[stake_key] = profile(proposed, stake_nanoton)
        if config["policy_change"]:
            result["policy"] = kernel.decision(revised)
        result["by_nanoton"] = revised
        result["candidate_by_nanoton"] = candidate_profiles
        result["diagnostics"] = diagnostics
        return result

    def _finish(self, rows, views, source):
        row = super()._finish(rows, views, source)
        active = row["profiles"] is not None
        previous = (
            {stake_key: baseline_outputs(row, stake_key) for stake_key in market.KEYS}
            if active
            else None
        )
        row["v3_plus"] = self.panel(
            row["t0"], views[0] if active else None, previous, row["v3"]["policy"]
        )
        return row

    def _closed(self, record):
        row = super()._closed(record)
        row["v3_plus"] = self.panel(row["t0"], None, None, row["v3"]["policy"])
        return row


def timeout(row):
    checked = runtime.timeout(row)
    if checked["over_budget"]:
        return {
            **checked,
            "v3_plus": {
                **checked["v3_plus"],
                "policy": {
                    "state": "abstain",
                    "stake_nanoton": None,
                    "reason": "local_timeout",
                },
            },
        }
    return checked


class Session:
    def __init__(self):
        self._model = Predictor()

    def __call__(self, readings):
        return timeout(journal.timed(self._model, readings))

    def one(self, factory, prefix, expected=None):
        return self([(factory, prefix, expected)])


def load():
    return Session()
