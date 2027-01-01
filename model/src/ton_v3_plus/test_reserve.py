"""Age-80 reserve model isolation and the gradient of its ordered regularizer."""

import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from . import reserve_audit, reserve_features, reserve_fit


class ReserveTests(unittest.TestCase):
    def test_derivative(self):
        gen = np.random.default_rng(413)
        z = gen.normal(size=(27, 18))
        labels = np.sort(gen.integers(2, size=(27, 6)), axis=1)[:, ::-1]
        point = gen.normal(size=(114,))
        with threadpool_limits(limits=1):
            _, gradient = reserve_fit.objective(point, z, labels)
            for _ in range(10):
                h = gen.normal(size=point.shape)
                a = reserve_fit.objective(point + 1e-5 * h, z, labels)[0]
                b = reserve_fit.objective(point - 1e-5 * h, z, labels)[0]
                self.assertAlmostEqual((a - b) / 2e-5, gradient @ h, places=5)

    def test_frozen_labels(self):
        train, test = reserve_fit.input_rows()
        for data, n, hits in ((train, 847, 41), (test, 606, 15)):
            self.assertEqual(len(data), n)
            self.assertEqual(sum(r["label"][3] for r in data), hits)
            self.assertTrue(
                all(sorted(r["label"], reverse=True) == r["label"] for r in data)
            )
        _, r = reserve_audit.assess("record", True)
        s = r["metrics"]["results"]
        self.assertEqual(s["series"]["crossings"], 0)
        self.assertLess(s["independent"]["upper"]["total_ton"], 0.0)
        self.assertFalse(r["promotion"] or r["execution_allowed"])

    def test_age(self):
        launch = {"account": "A", "activation_utc": 17, "request_sender": "B"}
        ev = {
            "account": "A",
            "side": "buy",
            "trader": "C",
            "transaction_lt": 20,
            "event_utc": 96,
            "quote_nanoton": 1000,
            "raised_funds_nanoton": 1000,
        }
        self.assertEqual(len(reserve_features.expand(launch, [ev])), 10)
        for bad in (
            {"event_utc": 97},
            {"event_utc": 16},
            {"account": "B"},
            {"raised_funds_nanoton": 999},
        ):
            with self.assertRaises(ValueError):
                reserve_features.expand(launch, [{**ev, **bad}])


if __name__ == "__main__":
    unittest.main()
