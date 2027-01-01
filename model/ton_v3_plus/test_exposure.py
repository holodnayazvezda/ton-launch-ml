"""Only fill-time ledgers and past weights are inputs to these probability laws."""

import unittest

import numpy as np

from tonml.core import read

from . import (
    arrivals_audit,
    arrivals_fit,
    day_audit,
    day_design,
    exposure_audit,
    exposure_design,
    exposure_fit,
    payoff_check,
    phase_check,
)
from . import day_math as dm
from . import exposure_features as ef
from . import exposure_math as em


class TestExposure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.launch = {
            "activation_utc": 17,
            "request_sender": "A",
            "account": "C",
            "parameters": {"on_sell_supply": 1000, "base_fee_bps": 300},
        }

    @staticmethod
    def tx(trader, age, lt, side, raw, supply):
        return {
            "side": side,
            "event_utc": 17 + age,
            "transaction_lt": lt,
            "trader": trader,
            "account": "C",
            "jetton_raw": raw,
            "circulating_supply_raw": supply,
            "raised_funds_nanoton": supply * 10**7,
        }

    def ledger(self, tape):
        return dict(zip(ef.FIELDS, ef.expand(self.launch, tape), strict=True))

    def test_orders_and_balance(self):
        buy = self.tx("A", 0, 3, "buy", 100, 100)
        pair = [
            buy,
            self.tx("B", 12, 4, "buy", 300, 400),
            self.tx("B", 12, 5, "sell", 200, 200),
        ]
        v = self.ledger(pair)
        self.assertEqual(v["issuer_share"], 0.5)
        self.assertEqual(v["concentration"], 0.5)
        self.assertEqual(v["external_flat_share"], 2 / 3)
        self.assertEqual(v["imbalance"], 0)
        self.assertTrue(self.ledger([])["zero_supply"])
        for last in (
            self.tx("B", 80, 5, "sell", 30, 70),
            self.tx("B", 79, 3, "buy", 25, 125),
            self.tx("B", 12, 4, "buy", 80, 190),
        ):
            with self.assertRaises(ValueError):
                self.ledger([buy, last])

    def test_unmeasured_transfer_not_hidden(self):
        v = self.ledger(
            [self.tx("A", 4, 1, "buy", 100, 100), self.tx("B", 5, 2, "sell", 50, 50)]
        )
        self.assertEqual(v["imbalance"], 0.5)
        self.assertEqual(v["issuer_share"], 1.0)

    def test_model_dimensions(self):
        extra = exposure_fit.load()
        self.assertEqual(len(extra["recent"]), 847)
        self.assertEqual(len(extra["late"]), 606)
        self.assertTrue(np.all(np.isfinite(extra["late"])))
        b = exposure_audit.frozen()
        self.assertEqual(len(b["inventory"]["mu"]), 8 + len(ef.FIELDS))
        with self.assertRaises(ValueError):
            em.probs(b["control"], np.zeros((1, 9)))
        self.assertFalse(read(exposure_design.REPORT)["promotion"])

    def test_cap_uses_dates_without_outcomes(self):
        days = np.array(["a"] * 8 + ["c"] * 3 + ["b"] * 5)
        w, counts = dm.balance(days, 4)
        self.assertAlmostEqual(w.mean(), 1.0)
        self.assertEqual(counts, {"a": [8, 4.0], "b": [5, 4.0], "c": [3, 3.0]})
        self.assertAlmostEqual(w[0] / w[8], 0.5)
        self.assertTrue(np.all(dm.balance(days, 10)[0] == 1.0))
        with self.assertRaises(ValueError):
            dm.balance(days, 0)

    def test_unweighted_reference(self):
        y = [0, 0, 1, 2, 3, 3, 4, 0, 1, 4] * 6
        x = np.random.default_rng(540).normal(size=(60, 4))
        a = em.fit(x, y)
        b = dm.multinomial(x, y, np.ones(60))
        np.testing.assert_allclose(em.probs(a, x), em.probs(b, x), atol=1.0e-8)
        seq = arrivals_fit.load()[0]["recent"]
        proc = dm.point_process(seq, np.ones(len(seq)))
        original = arrivals_audit.weights()["params"]
        for k in ("rate", "beta"):
            np.testing.assert_allclose(proc[k], original[k], rtol=1.0e-7, atol=1.0e-11)

    def test_zero_and_single_case(self):
        q = day_audit.model()
        b = payoff_check.load()
        phase = phase_check.load()
        inv = exposure_audit.frozen()
        for n in (0, 1):
            x = [[0.0] * 8] * n
            states = [[0.0] * len(ef.FIELDS)] * n
            flow, _ = em.apply(b, phase, inv, x, [[]] * n, states)
            self.assertEqual(flow.shape, (n, 5, 5))
            np.testing.assert_allclose(flow.sum(2), 1.0)
            m, wt, p = dm.forecast(b, phase, inv, q, x, [[]] * n, states)
            self.assertEqual(m.shape, (n, 9, 5))
            self.assertEqual(p.shape, (n, 5))
            np.testing.assert_allclose(m.sum(2), 1.0)
            for part in wt:
                for a in part:
                    self.assertEqual(a.shape, (n, 847))
                    np.testing.assert_allclose(a.sum(1), 1.0)

    def test_preserve_bands(self):
        report = read(day_design.REPORT)
        self.assertEqual(report["method"], day_audit.PIN)
        arm = report["metrics"]["scores"]
        for k in ["risk", "positive"]:
            self.assertAlmostEqual(
                arm["day_fixed"]["point"][k], arm["fixed"]["point"][k]
            )
        self.assertFalse(report["promotion"] or report["execution_allowed"])


if __name__ == "__main__":
    unittest.main()
