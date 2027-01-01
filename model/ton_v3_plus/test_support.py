"""Coverage, arithmetic and portable representation of the conditional return bounds."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from . import cash_curve, cash_data, cash_view, partition, support_view
from . import support_bound as bounds
from . import support_calc as c
from . import support_study as study


class SupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, data = study.validate()
        cls.inputs = data["late"]
        cls.bundle = cash_data.load()
        cls.sums, _ = support_view.precompute(cls.bundle)

    def test_interpolation(self):
        # The point -5 is exactly between the lower endpoint and the ordinary bound.
        x = np.array([-9, -5, -1, 0, 1], int)
        p = np.array([[0.2, 0.4, 0.1, 0.15, 0.15]])
        m, q, gap = c.transform(x, p, -9, np.array([-1]))
        self.assertAlmostEqual(gap[0], 0.4)
        self.assertAlmostEqual(q[0, 0], 0.4)
        self.assertAlmostEqual(np.sum(m * q), np.sum(x * p))
        self.assertEqual(m.tolist(), [[-9, -1, -1, 0, 1]])
        for y in (-9, -1, 0, 1):
            values = c.evaluate(m, q, np.array([y]), 1, gap)
            old = c.evaluate(x[None, :], p, np.array([y]), 1, gap)
            self.assertLess(values[0, 0], old[0, 0])
            self.assertAlmostEqual(values[0, 1], old[0, 1])

    def test_empty_gap(self):
        x = np.array([-20, -11, -5, -1])
        q = np.array([[0.2, 0.3, 0.5, 0.0]])
        for a in (-20, -19, -11):
            v, p, gap = c.transform(x, q, -20, np.array([a]))
            self.assertEqual(gap[0], 0.0)
            np.testing.assert_array_equal(p, q)
            np.testing.assert_array_equal(v[0], x)

    def test_static_all_sizes(self):
        n = 0
        for state in self.inputs:
            if state is None:
                continue
            for stake in partition.SIZES:
                result = bounds.static_stress(state, stake)
                if result and result["status"] == "ordinary":
                    n += 1
                    self.assertLessEqual(result["lower_nt"], result["exit_all_nt"])
                    self.assertLessEqual(result["exit_all_nt"], result["flat_nt"])
                    self.assertEqual(
                        result["threshold_units"] is None,
                        5 * result["exit_all_nt"] > -stake,
                    )
                    part = result["sale_fraction"]
                    self.assertTrue(part is None or 0 <= part <= 1)
        self.assertGreater(n, 1500)

    def test_portable_and_cdf(self):
        rows = study.resolution.late_rows()[0]
        for r in rows[::67]:
            size = partition.SIZES[r["j"]]
            bound = bounds.lower(self.inputs[r["id"]], size)
            table = self.bundle[1][str(size)]
            z = table.distribution(r["fee"], r["law"], r["risk"], r["plus"])
            bottom = -size - cash_curve.COST
            atoms = {}
            for block, w in z.blocks:
                for x in block.amounts:
                    rate = w / block.n
                    if bottom < x < bound:
                        p = (bound - x) / (bound - bottom)
                        atoms[bottom] = atoms.get(bottom, 0.0) + p * rate
                        atoms[bound] = atoms.get(bound, 0.0) + (1 - p) * rate
                    else:
                        atoms[x] = atoms.get(x, 0.0) + rate
            for bps in (-10000, -2000, 0, 1000):
                result = support_view.project(z, z.describe(bps), bound, self.sums)
                self.assertAlmostEqual(
                    result["projected_mass_at_minimum"], atoms[bottom], places=10
                )
                self.assertAlmostEqual(
                    result["projected_p_loss20"],
                    math.fsum(w for x, w in atoms.items() if 5 * x <= -size),
                    places=10,
                )
                self.assertAlmostEqual(
                    result["projected_p_reach_net"],
                    math.fsum(w for x, w in atoms.items() if x >= size * bps // 10000),
                    places=10,
                )
                for q, v in zip(
                    (0.1, 0.5, 0.9), result["projected_quantiles_nanoton"], strict=True
                ):
                    self.assertLessEqual(
                        math.fsum(w for x, w in atoms.items() if x < v), q + 1e-10
                    )
                    self.assertGreaterEqual(
                        math.fsum(w for x, w in atoms.items() if x <= v), q - 1e-10
                    )

    def test_no_possible_trade_or_missing_state(self):
        self.assertIsNone(bounds.lower(None, 10**9))
        self.assertIsNone(bounds.lower([100, 1, 1, 5, 300, 0, 0], 10**9))
        with self.assertRaises(ValueError):
            bounds.lower([100, 100, 10, 5, 300, 13, 0], 10**9)
        with self.assertRaises(ValueError):
            bounds.lower([100, 100, 10, 5, 300, 1, 0], 10**9)

    def test_coarse_units_and_minimum_mismatch(self):
        size = 10**8
        k = str(size)
        state = [1000, 10**12, 500, 10**12, 300, 0, 0]
        self.assertEqual(bounds.minimum(state, size), 1)
        item = {"p_loss20": 0.1}
        row = {
            "cash15": {"by_nanoton": {k: item}},
            "t0": 123,
            "profiles": {k: {"min_out_raw": "1"}},
        }
        with patch.object(bounds, "snapshot", return_value=state):
            support_view.attach(self.bundle, (self.sums, 1), row, {})
            self.assertEqual(item, {"p_loss20": 0.1, "curve_scenario": None})
            row["profiles"][k]["min_out_raw"] = "2"
            with self.assertRaisesRegex(ValueError, "Inconsistent quote"):
                support_view.attach(self.bundle, (self.sums, 1), row, {})

    def test_ambiguous_minimum_is_rejected(self):
        size = 10**8
        examples = [(300, i, -size - cash_curve.COST, 2) for i in range(7)]
        table = cash_curve.Table(size, examples)
        with self.assertRaisesRegex(ValueError, "Ambiguous bottom"):
            support_view.precompute((None, {str(size): table}))

    def test_rounded_display_does_not_overpromise(self):
        case = {
            "lower_nt": -200_000_001,
            "status": "ordinary",
            "threshold_units": 601101,
            "supply_units": 1000000,
            "sale_fraction": 0.601101,
        }
        text = list(
            support_view.describe(
                {"by_nanoton": {"1000000000": {"curve_scenario": case}}}
            )
        )
        self.assertIn("-20.01%", text[0])
        self.assertIn("60.12%", text[1])

    def test_disclosure(self):
        r = support_view.report()
        self.assertEqual(r["late"]["all"]["inside_gap"], 0)
        self.assertFalse(r["promotion"])
        self.assertGreater(
            r["late"]["all"]["arms"]["projected"]["vs_risk_error"]["delta"], 0
        )
        self.assertIn("границ", " ".join(support_view.overview(r)))

    def test_preserve_cash(self):
        examples = cash_view.Predictor(preload=False).demo()
        changes = 0
        for row in examples:
            if row["cash15"] is None:
                continue
            self.assertEqual(row["v3_plus"]["policy"], row["v3"]["policy"])
            self.assertFalse(row["cash15"]["support_precedes_launch"])
            for p in row["cash15"]["by_nanoton"].values():
                case = p and p["curve_scenario"]
                if not case:
                    continue
                self.assertFalse(case["execution_allowed"] or case["used_in_policy"])
                self.assertEqual(p["p_reach_net"], case["projected_p_reach_net"])
                changes += 1
        self.assertGreater(changes, 0)


if __name__ == "__main__":
    unittest.main()
