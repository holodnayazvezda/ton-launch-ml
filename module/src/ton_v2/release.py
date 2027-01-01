"""Offline predictor. A loaded object is reusable. No orders, RPC or wallet code."""

from __future__ import annotations

import gzip
import json
import math
import time
from hashlib import sha256

import ton_final_core as core
import ton_final_runtime as rt
import ton_lite
from tonml.core import DATA, ROOT, digest, read, require

from . import kernel as k
from . import market as m
from .pins import BUNDLE

BASE = DATA / "ton_fleet/model_v2"
BUNDLE_FILE = BASE / "runtime/bundle.json"
MEMORY = BASE / "corpus/roles.json.gz"
Reject = rt.Reject


def payload():
    require(
        BUNDLE_FILE.resolve() == BUNDLE_FILE and MEMORY.resolve() == MEMORY,
        "Indirect path",
    )
    b = read(BUNDLE_FILE, BUNDLE)
    conditions = b["conditions"]
    require(
        b["schema"] == k.SCHEMA
        and b["control"] == rt.MODEL
        and b["lite"] == ton_lite.TREE
        and b["cutoff"] == k.CUTOFF
        and k.CUTOFF * core.NS < b["issued_ns"] <= time.time_ns()
        and not b["execution_allowed"]
        and not b["live_validated"]
        and tuple(conditions["amounts"]) == m.SIZES
        and conditions["roundtrip_nanoton"] == k.e.COST
        and conditions["miss_nanoton"] == k.REFUSAL
        and conditions["budget_ms"] == k.BUDGET_MS
        and core.TERMS["clock_seconds"] == [15, 20, 80],
        "Incompatible version",
    )
    for name, h in b["source"].items():
        path = ROOT / name
        require(
            path.resolve() == path and digest(path) == h, "A pinned calculation changed"
        )
    models = b["models"]
    for head, width in (("cash", len(m.NAMES)), ("stress20", 168)):
        model = models[head]
        require(
            model["kind"] == "ridge"
            and len(model["w"]) == width
            and all(map(math.isfinite, model["w"]))
            and 0 < model["limit"] < 2,
            "Invalid coefficient shape",
        )
    for table in (models["payout_table"], b["comparators"]["stress_table"]):
        require(
            len(table) == 4
            and all(len(row) == 7 and all(map(math.isfinite, row)) for row in table),
            "Invalid conditional table",
        )
    raw = MEMORY.read_bytes()
    require(sha256(raw).hexdigest() == b["roles"], "Changed historical state")
    roles = json.loads(gzip.decompress(raw))
    require(
        set(roles) == {"buyers", "issuers"}
        and {n: len(records) for n, records in roles.items()} == b["actors"],
        "Incompatible historical state",
    )
    for records in roles.values():
        for key, row in records.items():
            require(
                len(key) == 64
                and len(row) == 9
                and all(type(n) is int for n in row)
                and 0 < row[1] <= k.CUTOFF
                and 0 <= min(row[2:7]) <= max(row[2:7]) <= row[0]
                and 0 <= min(row[7:]) <= max(row[7:]) <= 255,
                "Historical record after cutoff",
            )
    return b, roles


class Predictor(ton_lite.Predictor):
    """Create once for a batch. Only outcome-free, fully validated inputs reach the heads."""

    def __init__(self, *, preload=False):
        self._bundle, self._roles = payload()
        super().__init__(experimental=True, issuer_history=True, preload=preload)

    def __call__(self, inputs):
        if type(inputs) in (list, tuple) and 2 <= len(inputs) <= 3:
            from . import reader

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
            scores, shortlist = k.estimate(
                self._bundle["models"], self._roles, views[0]["prefix"], row["profiles"]
            )
        row["v2"] = {
            "schema": k.SCHEMA,
            "sha256": BUNDLE,
            "issued_ns": self.issued_ns,
            "weights_precede_launch": row["t0"] * core.NS >= self.issued_ns,
            "cutoff": k.CUTOFF,
            "policy": shortlist,
            "conditions": dict(self._bundle["conditions"], amounts=list(m.SIZES)),
            "by_nanoton": scores,
            "execution_allowed": False,
            "trading_signal": False,
            "live_validated": False,
        }
        return row

    def check(self, *, raw=False):
        summary = super().check(raw=raw)
        count = 0
        for row in self.demo():
            v2 = row["v2"]
            if row["status"] == "conflict":
                require(
                    v2["by_nanoton"] is None and v2["policy"]["state"] == "abstain",
                    "Conflict not suppressed",
                )
                continue
            for key, item in v2["by_nanoton"].items():
                require(
                    item is not None
                    and int(key) == item["stake_nanoton"]
                    and abs(
                        math.fsum(item["roi_components"].values())
                        - item["expected_capped_roi"]
                    )
                    < 1e-12,
                    "Amount mismatch",
                )
                count += 1
        require(count == 12, "Unexpected demo coverage")
        return dict(
            summary,
            v2_sha256=BUNDLE,
            v2_issued_utc=self._bundle["issued_utc"],
            v2_amounts_checked=count,
            roles=self._bundle["actors"].copy(),
        )


def load(*, preload=False):
    """Reusable checked read-only scoring instance."""
    return Predictor(preload=preload)
