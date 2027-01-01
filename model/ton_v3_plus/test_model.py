"""Portable runtime regression checks, including visible bad inputs and timeout."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ton_v2 import journal, market, release
from ton_v3 import cli as original
from ton_v3 import pins
from tonml.core import digest, read

from . import portable
from .sources import HOME


class Interface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = portable.load()
        cls.predict = cls.score._model
        cls.examples = release.rt.example_pairs()
        cls.cfg, cls.plan, cls.audit, cls.stamp = portable.configuration()

    def test_hashes(self):
        self.assertEqual(self.cfg["parent"], pins.BUNDLE)
        self.assertEqual(self.audit["candidate"], digest(HOME / "candidate.json"))
        self.assertEqual(self.plan["through_exclusive"], 1796083200)
        self.assertLessEqual(self.plan["max_maturity"], self.plan["through_exclusive"])
        self.assertNotIn("eager", self.cfg["trees"])
        self.assertEqual(
            len(read(HOME / "examples.json", self.cfg["examples"])),
            self.audit["policy"][
                "after_tests" if self.cfg["policy_change"] else "baseline"
            ]["selected"],
        )
        for name in self.cfg["enabled"]:
            item = self.audit["results"][name]
            self.assertTrue(item["passed"])
            for part in ("all", "december", "drop10"):
                self.assertLess(item["groups"][part]["delta"], 0)
            for hi in item["ci95"].values():
                self.assertLess(hi[1], 0)

    def test_all_cases(self):
        for inputs in self.examples:
            row = self.score(inputs)
            plus = row["v3_plus"]
            self.assertEqual(plus["sha256"], self.stamp)
            self.assertFalse(
                plus["execution_allowed"]
                or plus["trading_signal"]
                or plus["live_validated"]
            )
            self.assertFalse(plus["weights_precede_launch"])
            if row["status"] == "conflict":
                self.assertIsNone(plus["by_nanoton"])
                self.assertIsNone(plus["candidate_by_nanoton"])
                self.assertEqual(plus["policy"]["state"], "abstain")
                continue
            if not self.cfg["policy_change"]:
                self.assertEqual(plus["policy"], row["v3"]["policy"])
            for k in market.KEYS:
                old = portable.tuple_v3(row, k)
                final = plus["by_nanoton"][k]
                self.assertEqual(final is None, old is None)
                if old is None:
                    continue
                for i, (label, col) in enumerate(
                    zip(portable.LABELS, portable.COLUMNS, strict=True)
                ):
                    self.assertEqual(
                        final[col],
                        plus["candidate_by_nanoton"][k][col]
                        if label in self.cfg["enabled"]
                        else old[i],
                    )
                    if i:
                        self.assertTrue(0 < final[col] < 1)

    def test_timeout(self):
        row = self.predict(self.examples[0])
        snap = row["v3_plus"]["policy"].copy()
        ontime = portable.timeout(journal.attach(row, 40_000_000))
        late = portable.timeout(journal.attach(row, 40_000_001))
        self.assertFalse(ontime["over_budget"])
        self.assertTrue(late["over_budget"])
        for layer in ("v2", "v3", "v3_plus"):
            self.assertNotEqual(late[layer]["policy"]["state"], "watch")
        self.assertEqual(late["v3_plus"]["policy"]["reason"], "local_timeout")
        self.assertEqual(row["v3_plus"]["policy"], snap)

    def test_repeat_and_invalid(self):
        x = self.examples[0][:1]
        answer = self.predict(x)
        multiple = self.predict(x * 3)
        self.assertEqual(answer["v3_plus"], multiple["v3_plus"])
        self.assertEqual(multiple["distinct_file_pairs"], 1)
        with self.assertRaises(release.Reject):
            self.score(x * 4)
        with self.assertRaises(release.Reject):
            self.score([])
        with self.assertRaises(release.Reject):
            self.score([(x[0][0], x[0][1], ["0" * 64, "0" * 64])])
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "wrong.json"
            raw.write_bytes(b'{"transactions":[]}')
            with self.assertRaises(release.Reject):
                self.score.one(raw, raw)

    def test_historical_delivery(self):
        n_active = n_missing = n_conflict = 0
        for items in original.jobs().values():
            for item in items:
                row = self.predict(item)
                info = row["v3_plus"]
                if row["status"] in ("closed", "conflict"):
                    self.assertTrue(
                        info["by_nanoton"] is None
                        or all(v is None for v in info["by_nanoton"].values())
                    )
                    self.assertEqual(info["policy"]["state"], "abstain")
                    n_conflict += row["status"] == "conflict"
                    continue
                for key in market.KEYS:
                    n_active += info["by_nanoton"][key] is not None
                    n_missing += info["by_nanoton"][key] is None
                    self.assertEqual(
                        info["by_nanoton"][key] is None,
                        row["v3"]["by_nanoton"][key] is None,
                    )
        self.assertGreater(n_conflict, 0)
        self.assertGreater(n_active, 250)
