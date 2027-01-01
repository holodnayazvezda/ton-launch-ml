"""Ordinary curve and unresolved settlement must never be conflated."""

import math
import unittest

import numpy as np

from . import anchor_view as a
from . import bounded_math as fitting
from . import bounded_view as view
from . import cash_curve, cash_view, local_api


class TestBounds(unittest.TestCase):
    def test_synthetic_projection(self):
        stake = 10**9
        bottom = -stake - cash_curve.COST
        nt = np.array(
            [bottom, -700_000_000, -200_000_000, -cash_curve.MISS, 90_000_000]
        )
        p = np.array([[0.03, 0.22, 0.35, 0.30, 0.10]] * 3)
        floor = np.array([-100_000_000, -200_000_000, -990_000_000])
        y = np.array([bottom, 0, 90_000_000])
        v, ok = fitting.compare(nt, p, p, y, stake, floor)
        self.assertTrue(ok.all())
        self.assertAlmostEqual(v[0, 1, 6], 0.57)
        self.assertAlmostEqual(v[1, 1, 6], 0.22)
        self.assertAlmostEqual(v[2, 1, 6], 0.0)
        np.testing.assert_array_equal(v[:, 2, 6], 0.0)
        np.testing.assert_allclose(v[:, 2, 3], v[:, 1, 3])
        np.testing.assert_allclose(v[:, 2, 12], v[:, 1, 12])
        self.assertTrue(np.all(v[:, 2, 0] <= v[:, 1, 0] + 1e-10))
        self.assertGreater(v[0, 2, 5], v[0, 1, 5])
        self.assertAlmostEqual(v[1, 2, 4], v[1, 1, 4])
        self.assertLess(v[0, 2, 4], v[0, 1, 4])
        _, allowed = fitting.compare(nt, p, p, nt[1:4], stake, floor)
        self.assertEqual(allowed.tolist(), [False, True, True])

    def test_shifted_measure_with_ties(self):
        size = 10**9
        low = -size - cash_curve.COST
        x = [-900_000_000, -500_000_000, -500_000_000, -200_000_000]
        col = a.Column(x, [0, 1, 2, 3], [0.08, 0.22, 0.30, 0.4], 0.45)
        for shift in (-1.0, -0.12, 0.0, 0.1, 0.13, 1.0):
            for limit in (
                -910_000_000,
                -900_000_000,
                -500_000_000,
                -499_999_999,
                -300_000_000,
                -200_000_000,
                -160_000_000,
            ):
                by_x = {k: col.cdf(k, shift) - col.cdf(k - 1, shift) for k in set(x)}
                moved = math.fsum(t for k, t in by_x.items() if k < limit)
                delta = math.fsum(
                    t * (limit - k) / (limit - low)
                    for k, t in by_x.items()
                    if k < limit
                )
                base = {
                    "stake_nanoton": size,
                    "p_writeoff": 0.01,
                    "p_loss20": 0.46,
                    "net_target_bps": -5000,
                }
                depth = {
                    "quantiles_nanoton": [-500_000_000, 20, 40],
                    "p_reach_net": 0.7,
                }
                q = view.project([col], shift, limit, depth, base)
                self.assertAlmostEqual(q["moved_mass"], moved)
                self.assertAlmostEqual(q["mass_at_minimum"], 0.01 + delta)
                self.assertAlmostEqual(
                    q["p_loss20"], 0.46 if limit <= -200_000_000 else 0.01 + delta
                )
                self.assertAlmostEqual(
                    q["p_reach_net"], 0.99 - delta if limit >= -500_000_000 else 0.7
                )
                for value in q["quantiles_nanoton"]:
                    self.assertTrue(value == low or value >= limit)

    def test_rank_at_exact_bottom_with_repeated_amounts(self):
        size = 100_000_000
        low = -size - cash_curve.COST
        limit = -cash_curve.COST
        for j, rank in enumerate((0.1, 0.5, 0.9)):
            x = limit - int(rank * size)
            col = a.Column([x] * 3, [0, 1, 2], [0.1, 0.3, 0.25], 1.0)
            base = {
                "stake_nanoton": size,
                "p_writeoff": 0.0,
                "p_loss20": 1.0,
                "net_target_bps": 2000,
            }
            depth = {"quantiles_nanoton": [x] * 3, "p_reach_net": 0.0}
            q = view.project([col], 0.0, limit, depth, base)
            self.assertEqual(q["mass_at_minimum"], rank)
            self.assertEqual(
                q["quantiles_nanoton"], [low] * (j + 1) + [limit] * (2 - j)
            )
            for u in (-1, 1):
                shifted = a.Column([x + u] * 3, [0, 1, 2], [0.1, 0.3, 0.25], 1.0)
                q = view.project([shifted], 0.0, limit, depth, base)
                self.assertEqual(q["quantiles_nanoton"][j], low if u < 0 else limit)

    def test_ten_nanoton_band(self):
        size = 1_000_000_000
        low = -size - cash_curve.COST
        c = a.Column([low + 9] * 3, [0, 1, 2], [0.1, 0.3, 0.25], 1.0)
        base = {
            "stake_nanoton": size,
            "p_writeoff": 0.0,
            "p_loss20": 1.0,
            "net_target_bps": 2000,
        }
        depth = {"quantiles_nanoton": [low + 9] * 3, "p_reach_net": 0.0}
        q = view.project([c], 0.0, low + 10, depth, base)
        self.assertEqual(q["mass_at_minimum"], 0.1)
        self.assertEqual(q["quantiles_nanoton"], [low, low + 10, low + 10])

    def test_preconditions(self):
        size = 10**9
        low = -size - cash_curve.COST
        base = {"stake_nanoton": size}
        for floor, shift in ((low, 0.0), (-1, 0.0), (-cash_curve.MISS, math.nan)):
            with self.assertRaises(ValueError):
                view.project([], shift, floor, {}, base)
        with self.assertRaises(ValueError):
            view.project([a.Column([low], [0], [1.0], 1.0)], 0.0, low + 1, {}, base)

    def test_actual_late(self):
        doc = view.report()
        for key in ("late", "corrected", "rolling"):
            q = doc[key]["all"]
            self.assertEqual(
                q["unsupported"] + q["violations"] + q["crps_increases"], 0
            )
            q = q["arms"]
            self.assertGreater(q["depth"]["invalid_profiles"], 0)
            self.assertEqual(q["bounded"]["invalid_profiles"], 0)
            self.assertAlmostEqual(
                q["bounded"]["crps_upper"], q["depth"]["crps_upper"], places=10
            )
        self.assertEqual(doc["late"]["all"]["arms"]["depth"]["invalid_profiles"], 151)

    def test_missing_and_real(self):
        meta = {"by_nanoton": {"1000000000": None, "100000000": {"depth": None}}}
        view.attach(None, 20, {"cash15": meta, "t0": 0})
        self.assertFalse(meta["bounded_precedes_launch"])
        self.assertEqual(list(view.describe(meta)), [])
        rows = cash_view.Predictor(preload=False, target=500).demo()
        checks = 0
        for row in rows:
            if row["cash15"] is None:
                continue
            result = local_api._early(row)
            self.assertFalse(result.bounded_precedes_launch)
            self.assertEqual(row["v3_plus"]["policy"], row["v3"]["policy"])
            for p in result.profiles:
                if p.cash is None or p.cash.depth is None:
                    continue
                q = p.cash.depth.ordinary_exit
                if q is None:
                    continue
                checks += 1
                depth = row["cash15"]["by_nanoton"][str(p.stake_nanoton)]["depth"]
                b = depth["ordinary_exit"]
                self.assertEqual(depth["p_reach_net"], b["p_reach_net"])
                self.assertFalse(b["execution_allowed"] or b["used_in_policy"])
                self.assertGreaterEqual(q.mass_at_minimum, p.p_writeoff - 1e-12)
                for v in q.quantiles_nanoton:
                    self.assertTrue(
                        v == -p.stake_nanoton - cash_curve.COST or v >= q.lower_nt
                    )
        self.assertGreater(checks, 0)


if __name__ == "__main__":
    unittest.main()
