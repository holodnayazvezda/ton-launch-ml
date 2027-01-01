"""Offline predictor. A loaded object is reusable. No orders, RPC or wallet code."""

from __future__ import annotations

import gzip
import json
import math
import time
from hashlib import sha256

from model.engine.baseline import predictor, stress
from model.engine.baseline import scoring as core
from model.engine.common.artifacts import DATA, ROOT, digest, read, require
from model.engine.common.manifest import BASELINE_BUNDLE as BUNDLE
from model.engine.policy import selection
from model.engine.pricing import execution

BASE = DATA / "payouts"
BUNDLE_FILE = BASE / "runtime/bundle.json"
MEMORY = core.DATA / "roles.json.gz"
Reject = predictor.Reject


def payload():
    require(
        BUNDLE_FILE.resolve() == BUNDLE_FILE and MEMORY.resolve() == MEMORY,
        "Indirect path",
    )
    bundle = read(BUNDLE_FILE, BUNDLE)
    conditions = bundle["conditions"]
    require(
        bundle["schema"] == selection.SCHEMA
        and bundle["control"] == predictor.MODEL
        and bundle["lite"] == stress.TREE
        and bundle["cutoff"] == selection.CUTOFF
        and selection.CUTOFF * core.NS < bundle["issued_ns"] <= time.time_ns()
        and not bundle["execution_allowed"]
        and not bundle["live_validated"]
        and tuple(conditions["amounts"]) == execution.SIZES
        and conditions["roundtrip_nanoton"] == selection.costs.COST
        and conditions["miss_nanoton"] == selection.REFUSAL
        and conditions["budget_ms"] == selection.BUDGET_MS
        and core.TERMS["clock_seconds"] == [15, 20, 80],
        "Incompatible version",
    )
    for name, expected_digest in bundle["source"].items():
        path = ROOT / name
        require(
            path.resolve() == path and digest(path) == expected_digest,
            "A pinned calculation changed",
        )
    models = bundle["models"]
    for head, width in (("cash", len(execution.NAMES)), ("stress20", 168)):
        model = models[head]
        require(
            model["kind"] == "ridge"
            and len(model["w"]) == width
            and all(map(math.isfinite, model["w"]))
            and 0 < model["limit"] < 2,
            "Invalid coefficient shape",
        )
    for table in (models["payout_table"], bundle["comparators"]["stress_table"]):
        require(
            len(table) == 4
            and all(len(row) == 7 and all(map(math.isfinite, row)) for row in table),
            "Invalid conditional table",
        )
    raw = MEMORY.read_bytes()
    require(sha256(raw).hexdigest() == bundle["roles"], "Changed historical state")
    roles = json.loads(gzip.decompress(raw))
    require(
        set(roles) == {"buyers", "issuers"}
        and {n: len(records) for n, records in roles.items()} == bundle["actors"],
        "Incompatible historical state",
    )
    for records in roles.values():
        for key, row in records.items():
            require(
                len(key) == 64
                and len(row) == 9
                and all(type(n) is int for n in row)
                and 0 < row[1] <= selection.CUTOFF
                and 0 <= min(row[2:7]) <= max(row[2:7]) <= row[0]
                and 0 <= min(row[7:]) <= max(row[7:]) <= 255,
                "Historical record after cutoff",
            )
    return bundle, roles


class Predictor(stress.Predictor):
    """Create once for a batch. Only outcome-free, fully validated inputs reach the heads."""

    def __init__(self, *, preload=False):
        self._bundle, self._roles = payload()
        super().__init__(experimental=True, issuer_history=True, preload=preload)

    def __call__(self, inputs):
        if type(inputs) in (list, tuple) and 2 <= len(inputs) <= 3:
            from model.engine.baseline import validation as reader

            return reader.group(self, inputs)
        return super().__call__(inputs)

    @property
    def issued_ns(self):
        return self._bundle["issued_ns"]

    def _finish(self, rows, views, source):
        row = super()._finish(rows, views, source)
        scores = None
        shortlist = {"state": "abstain", "reason": "conflict", "stake_nanoton": None}
        if row["profiles"] is not None:
            scores, shortlist = selection.estimate(
                self._bundle["models"], self._roles, views[0]["prefix"], row["profiles"]
            )
        row["v2"] = {
            "schema": selection.SCHEMA,
            "sha256": BUNDLE,
            "issued_ns": self.issued_ns,
            "weights_precede_launch": row["t0"] * core.NS >= self.issued_ns,
            "cutoff": selection.CUTOFF,
            "policy": shortlist,
            "conditions": dict(
                self._bundle["conditions"], amounts=list(execution.SIZES)
            ),
            "by_nanoton": scores,
            "execution_allowed": False,
            "trading_signal": False,
            "live_validated": False,
        }
        return row
