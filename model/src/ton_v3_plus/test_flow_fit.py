"""Checks on isolated fixtures and the portable, anonymised experiment matrices."""

from __future__ import annotations

import unittest

import numpy as np

from . import flow_fit as f


class FlowTest(unittest.TestCase):
    def test_fill_only_in_fit(self):
        rows = [{"x": [1.0], "f": {"b": v, "other": None}} for v in (1, 5, None)]
        spec = f.imputation(rows, ["b", "other"])
        self.assertEqual(
            spec, {"columns": ["b"], "means": {"b": 3.0}, "missing": ["b"]}
        )
        test = [{"x": [7.0], "f": {"b": v, "other": 50}} for v in (None, 0, 500.0)]
        np.testing.assert_array_equal(
            f.design(test, spec), [[7.0, 3.0, 1.0], [7.0, 0.0, 0.0], [7.0, 500.0, 0.0]]
        )
        self.assertEqual(spec["means"], {"b": 3.0})

    def test_issuer_resampling(self):
        low, high = f.ci95(np.array([-1.0, 1.0, 0.0]), np.array([3, 3, 7]))
        self.assertEqual([low, high], [0.0, 0.0])

    def test_scaling(self):
        x = f.normalized(np.array([1.0, -40.0, 9.0]), np.zeros(3), np.ones(3))
        np.testing.assert_array_equal(x, [1.0, -5.0, 5.0])

    def test_brier_control(self):
        y = np.array([0.0, 1.0, 1.0, 0.0])
        ref = np.full(4, 0.5)
        q = f.comparison(
            y, ref, y, np.arange(4), np.array(["a", "a", "b", "b"]), y == 1
        )
        self.assertAlmostEqual(q["brier_delta"], -0.25)
        self.assertEqual(q["reduction_pct"], 100.0)
        self.assertEqual(q["issuer_ci95"], [-0.25, -0.25])

    def test_evidence(self):
        pack = f.evidence()
        plan = f.read(
            f.d.OUT / "acquisition.json",
            "20a6b9b24dc53dd7c0ca21339eecde15a33d3fe2ccaad166cbbd6a80bc8e988a",
        )
        self.assertEqual(f.digest(f.__file__), plan["code"]["flow_fit"])
        self.assertEqual(plan["code"]["flow_source"], pack["source"])
        self.assertEqual(plan["checks"]["features.py"], pack["features"])
        self.assertLess(plan["time_ns"], f.read(f.d.OUT / "summary.json")["started_ns"])
        for age, expected in (("15", 0.12282519638660264), ("80", 0.08266025187908246)):
            train = pack["data"][age]["train"]
            test = pack["data"][age]["test"]
            base = f.fit(train, "buy", [])
            actual = f.predict(base, test)
            y = np.array([v["y"]["buy"] for v in test])
            self.assertAlmostEqual(
                float(np.mean((actual - y) ** 2)), expected, places=9
            )
            self.assertFalse(
                any("token" in v or "wallet" in v["f"] for v in train + test)
            )

    def test_coverage_control(self):
        pack = f.evidence()
        control = f.names("coverage", pack["roles"])
        self.assertTrue(set(f.names("retained", pack["roles"])).issubset(control))
        for field in (
            "issuer_log_balance",
            "low_balance_share",
            "busy_share",
            "issuer_tx_count",
            "issuer_funding_share",
        ):
            self.assertNotIn(field, control)
            self.assertIn(field, f.names("all", pack["roles"]))


if __name__ == "__main__":
    unittest.main()
