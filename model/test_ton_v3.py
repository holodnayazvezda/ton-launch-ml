"""Portable acceptance tests. No network. Raw transaction checks require pytoniq-core."""

from __future__ import annotations

import unittest
from copy import deepcopy
from importlib.util import find_spec
from io import BytesIO
from unittest.mock import patch

import ton_final_batch as batch
from ton_v2 import journal, market, release
from ton_v3 import (
    api,
    cash,
    cli,
    combine,
    evidence,
    flow,
    forest,
    grade,
    net,
    peers,
    pins,
    replay,
    runtime,
)
from tonml.core import digest, read

RAW = find_spec("pytoniq_core") is not None


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = api.Predictor(profit=True)
        cls.rows = cls.model.demo()
        cls.view = release.rt.examples()[0]
        cls.config = cls.model.v3_config

    def test_pins(self):
        self.assertEqual(digest(runtime.HOME / "bundle.json"), pins.BUNDLE)
        self.assertEqual(self.config["enabled"], ["failed"])
        self.assertEqual(self.config["v2"], release.BUNDLE)
        self.assertFalse(self.config["execution_allowed"])
        self.assertGreater(self.config["future"][0] * 10**9, self.config["issued_ns"])
        self.assertEqual(
            [x["weight"] for x in self.config["methods"]], [0.0, 0.0, 0.0, 0.25]
        )
        self.assertEqual(forest.WIDTH, {"template_et": 264, "peer_et": 425})

    def test_unmodified_v2(self):
        original = release.Predictor().demo()
        for row, old in zip(self.rows, original, strict=True):
            self.assertEqual(
                {k: v for k, v in row.items() if k not in ("v3", "profit_diagnostic")},
                old,
            )
            self.assertEqual(row["v2"]["policy"], row["v3"]["policy"])
            self.assertFalse(row["v3"]["execution_allowed"])
            self.assertFalse(row["v3"]["trading_signal"])
            self.assertFalse(row["v3"]["live_validated"])
            self.assertFalse(row["v3"]["weights_precede_launch"])
            if row["profiles"] is None:
                self.assertIsNone(row["v3"]["by_nanoton"])
                self.assertNotIn("profit_diagnostic", row)
                continue
            for key, head in row["v3"]["by_nanoton"].items():
                law = row["profiles"][key]["events"]
                self.assertAlmostEqual(
                    head["p_nominal_up20"], sum(law[v] for v in release.core.EVENTS[5:])
                )
                self.assertEqual(head["roi_change_vs_v2"], 0.0)
                self.assertEqual(head["risk_change_vs_v2"], 0.0)
                self.assertEqual(head["stake_nanoton"], int(key))
                self.assertTrue(0 < head["p_nominal_miss"] < 1)
                self.assertTrue(
                    0 < row["profit_diagnostic"]["p_stressed_positive"][key] < 1
                )

    def test_joint_ensemble_exact(self):
        y = forest.evaluate(
            self.model._forests, self.model._peer_state, self.model._roles, self.view
        )
        self.assertEqual(len(y), 24)
        row = self.rows[0]
        for j, key in enumerate(market.KEYS):
            miss = row["profiles"][key]["events"][release.core.EVENTS[0]]
            self.assertAlmostEqual(
                row["v3"]["by_nanoton"][key]["p_nominal_miss"],
                0.75 * miss + 0.25 * y[12 + j],
                places=13,
            )

    def test_float32_boundary(self):
        leaf1 = [2.0] * 24
        leaf2 = [3.0] * 24
        model = [([(0, 1.0, -1, -2)], [leaf1, leaf2])]
        self.assertEqual(forest.predict_one(model, (1.0 + 1.0e-9,)), leaf1)
        self.assertEqual(forest.predict_one(model, (1.0 + 1.0e-6,)), leaf2)

    def test_timeout_removes_watch_only_after_40ms(self):
        r = deepcopy(self.rows[0])
        for version in ("v2", "v3"):
            r[version]["policy"] = {
                "state": "watch",
                "stake_nanoton": 100000000,
                "reason": "positive_estimate",
            }
        self.assertEqual(
            runtime.timeout(journal.attach(r, 40_000_000))["v3"]["policy"]["state"],
            "watch",
        )
        late = runtime.timeout(journal.attach(r, 40_000_001))
        for version in ("v2", "v3"):
            self.assertEqual(late[version]["policy"]["reason"], "local_timeout")
            self.assertIsNone(late[version]["policy"]["stake_nanoton"])
        self.assertEqual(r["v3"]["policy"]["state"], "watch")
        with self.assertRaises(ValueError):
            runtime.timeout({**late, "over_budget": False})

    def test_shifted_tree_does_not_change_base(self):
        orig = (0.20, 0.12, 0.17, 0.08)
        extreme = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        self.assertEqual(
            combine.predict(market.SIZES[0], orig, extreme, self.config["methods"])[:3],
            list(orig[:3]),
        )

    def test_history(self):
        cases = cli.historical(profit=True)
        self.assertEqual(len(cases), 26)
        self.assertEqual(cases[-1]["simulation"]["outcome"], "unknown")
        last = 10
        for i, r in enumerate(cases, 1):
            self.assertEqual(i, r["case"])
            self.assertLess(r["training_cut"], r["t0"])
            self.assertEqual(sum(p["executed_scenario"] for p in r["estimates"]), 1)
            self.assertTrue(
                all(
                    0 <= p["p_stressed_positive_experimental"] <= 1
                    for p in r["estimates"]
                )
            )
            last += r["simulation"]["pnl"]
            self.assertAlmostEqual(r["simulation"]["balance"], last)

    def test_head_decisions(self):
        card = cli.card(profit=True)
        hist = card["development"]
        self.assertEqual(hist["policies"]["v2"], hist["policies"]["selected"])
        self.assertTrue(hist["scores"]["failed"]["passed"])
        self.assertTrue(
            all(not hist["scores"][h]["passed"] for h in ("roi", "risk", "gain"))
        )
        self.assertFalse(card["profit_diagnostic"]["passed"])
        self.assertEqual(card["development"]["profiles"], 30937)
        self.assertEqual(card["development"]["cuts"], 154)
        self.assertEqual(hist["policies"]["selected"]["selected"], 323)
        self.assertEqual(hist["policies"]["selected"]["positive"], 127)

    def test_profit_label_and_clock(self):
        m = cash.load()
        self.assertLessEqual(m["latest"], m["cutoff"])
        self.assertLessEqual(net.load()["latest"], m["cutoff"])
        self.assertEqual(
            cash.predict(
                [0.0, 0.0, 0.0, 0.0, 0.25, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ),
            0.25,
        )
        with self.assertRaises(ValueError):
            cash.predict(m["table"][0], [1.0] * 7)
        for sub, stamp in [("cash", evidence.CASH_AUDIT), ("net", evidence.NET_AUDIT)]:
            check = read(forest.ROOT / sub / "audit.json", stamp)
            self.assertEqual(len(check["folds"]), 154)
            self.assertTrue(all(last <= cut for cut, last, *_ in check["folds"]))
            self.assertEqual(sum(v[-1] for v in check["folds"]), 30937)


class TimeSafety(unittest.TestCase):
    def setUp(self):
        self.px = deepcopy(release.rt.examples()[0]["prefix"])
        self.px["events"] = []
        self.t = self.px["launch"]["activation_utc"]
        self.owner = self.px["launch"]["request_sender"]

    def add(self, who, side="buy", age=1):
        self.px["events"].append(
            {
                "side": side,
                "event_utc": self.t + age,
                "trader": who,
                "quote_nanoton": 42,
                "raised_funds_nanoton": 42,
                "jetton_raw": 1,
            }
        )

    def test_buyers_only_and_unique(self):
        self.add(self.owner)
        self.add("A", "sell")
        self.assertEqual(peers.groups(self.px)[4:], (None,) * 4)
        self.add("B")
        old = peers.groups(self.px)
        self.add("b")
        self.assertEqual(peers.groups(self.px), old)
        self.add("a")
        self.assertIsNotNone(peers.groups(self.px)[5])

    def test_15s_strict(self):
        self.add("X", age=14)
        self.assertTrue(any(peers.groups(self.px)))
        self.add("Y", age=15)
        with self.assertRaises(ValueError):
            peers.groups(self.px)
        with self.assertRaises(ValueError):
            flow.signed_flow(self.px, (1, 1, 1, None, None, 1))

    def test_future_memory_and_order(self):
        keys = peers.groups(self.px)
        state = {}
        self.assertEqual(set(peers.features(state, keys, self.t)), {0.0})
        peers.observe(state, keys, self.t, [1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            peers.features(state, keys, self.t - 1)
        with self.assertRaises(ValueError):
            peers.observe(state, keys, self.t - 1, [1.0] * 6)
        current = peers.features(state, keys, self.t)
        older = peers.features(state, keys, self.t + 14 * 86400)
        self.assertEqual(current[1], 1.0)
        self.assertEqual(older[1], 0.5)
        self.assertEqual(older[0], current[0])

    def test_empty_holdout_is_explicit(self):
        data = grade.stats([])
        self.assertEqual(data["n"], 0)
        self.assertNotIn("brier_miss", data["v3"])

    def test_score_comparison_detects_change(self):
        with self.assertRaises(ValueError):
            replay.same({"x": [0.1, 0.2]}, {"x": [0.2, 0.1]})
        with self.assertRaises(ValueError):
            replay.same(False, 0)


@unittest.skipUnless(RAW, "Raw TON pages require pytoniq-core")
class Raw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = api.load(profit=True)
        cls.samples = cli.jobs()

    def test_closed_curve(self):
        triples = self.samples["busiest_three"][0]
        with patch.object(
            release.core, "parse_pair", wraps=release.core.parse_pair
        ) as calls:
            item = self.session._model(triples)
            self.assertEqual(calls.call_count, 1)
        self.assertEqual(item["status"], "closed")
        self.assertEqual(item["v3"]["policy"]["reason"], "graduated_in_prefix")
        self.assertFalse(item["execution_allowed"])
        self.assertIsNone(item["profiles"])
        self.assertTrue(all(x is None for x in item["v3"]["by_nanoton"].values()))
        self.assertNotIn("profit_diagnostic", item)

    def test_pin_mismatch_with_repeat(self):
        group = self.samples["busiest_three"][0]
        a, b, _ = group[0]
        with self.assertRaises(release.Reject):
            self.session([group[0], (a, b, ["0" * 64] * 2)])
        with self.assertRaises(release.Reject):
            self.session([group[0], self.samples["archive"][0][0]])

    def test_conflict(self):
        records = [self.session._model(group) for group in self.samples["three"]]
        conflict = [item for item in records if item["status"] == "conflict"]
        self.assertEqual(len(conflict), 1)
        self.assertIsNone(conflict[0]["v3"]["by_nanoton"])
        self.assertNotIn("profit_diagnostic", conflict[0])

    def test_invalid_line_recovers(self):
        root = replay.ROOT / "archival"
        line = (root / "jobs.jsonl").read_bytes().splitlines()[0]
        payload = (
            b'{"id":"invalid","id":"duplicate"}\n'
            + b"a" * (batch.LIMIT + 1)
            + b"\n"
            + line
            + b"\n"
        )
        r = list(batch.stream(self.session, BytesIO(payload), root))
        self.assertEqual([v["status"] for v in r], ["invalid", "invalid", "observed"])
        self.assertTrue(all("v3" not in v for v in r[:2]))
        self.assertFalse(r[-1]["execution_allowed"])

    def test_all_archival_predictions(self):
        seen = set()
        result = replay.verify_one(
            "archival", evidence.ARCHIVAL, self.session._model, seen
        )
        self.assertEqual(result["scores"]["n"], 90)
        self.assertEqual(len(seen), 90)
        self.assertEqual(result["scores"]["active"], 89)
        self.assertEqual(result["scores"]["v3"]["selected"], 0)
        if evidence.REPLAY:
            self.assertGreaterEqual(replay.verify()["verified"], len(seen))


if __name__ == "__main__":
    unittest.main()
