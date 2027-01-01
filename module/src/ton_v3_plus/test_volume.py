"""Hand-computable distributions and chronology for the size-dependent process."""

import math
import unittest

import numpy as np

from . import volume_audit
from . import volume_design as d
from . import volume_math as m


class VolumeTest(unittest.TestCase):
    def test_exact_marks(self):
        seq = [[0, 0], [4, 0], [5, 1], [9, 1], [10, 2], [10, 2]]
        expected = [(t, i) for i, (t, c) in enumerate(seq)]
        self.assertEqual(m.typed(seq, [100, [24, 25, 24, 26, -20, -25]], 80), expected)
        for events, values in (
            ([(80, 0)], [1]),
            ([(1, 0)], [-1]),
            ([(1, 2)], [1]),
            ([(1, 1)], [0]),
            ([(1, 0)], []),
        ):
            with self.assertRaises(ValueError):
                m.typed(events, [10, values], 80)

    def test_rounding(self):
        for v in range(-500, 501):
            a, b, c = [m.signed_ticks(v, 301, k) for k in ("floor", "nearest", "ceil")]
            self.assertTrue(
                a * 301 <= v * d.TICKS <= c * 301
                and a <= b <= c
                and abs(b * 301 - v * d.TICKS) <= 150
            )

    def test_gap_counts_no_immigration(self):
        # Age 80..84 has an independent baseline, no excitation, hence zero credits.
        q = m.Kernel(np.zeros((165, 6)), np.zeros((6, 3, 6)), 6)
        q.rates[:5, :] = 0.25
        z = q.exposures([[], [(79, 0)]])
        np.testing.assert_array_equal(q.external(z), [0.0, 0.0])
        with self.assertRaises(ValueError):
            q.exposures([[(80, 0)]])

    def test_hidden_parent(self):
        # A creator buy in the hidden second 84 can produce a counted event afterwards.
        q = m.Kernel(np.zeros((165, 6)), np.zeros((6, 3, 6)), 6)
        q.rates[4, 3] = 0.1
        q.beta[3, 1, 1] = 0.9
        expected = 1 - math.exp(-0.1 * (1 - math.exp(-0.9 * (1 - math.exp(-160 / 20)))))
        self.assertAlmostEqual(q.external(q.exposures([[]]))[0], expected)

    def test_lattice_poisson(self):
        # +0.5 of the required amount per event. Two or more events suffice.
        q = m.Kernel(np.zeros((165, 6)), np.zeros((6, 3, 6)), 6)
        q.rates[:, 1] = 0.01
        laws = [[[d.TICKS // 2, 1]] for _ in range(6)]
        value, err = q.cdf(q.exposures([[]]), laws)
        self.assertAlmostEqual(value[0], 1 - 2.6 * math.exp(-1.6), places=11)
        self.assertLess(err[0], 1e-10)
        value, err = q.cdf(q.exposures([[]]), [[[-d.TICKS, 1]] for _ in range(6)])
        self.assertLess(value[0], 1e-11)

    def test_zero_eligible(self):
        p, err = volume_audit.v.forecast(
            volume_audit.model()["model"], [], [], [], interval=True
        )
        self.assertTrue(all(not len(v) for v in (*p.values(), *err.values())))
        self.assertEqual(
            volume_audit.summarize([], [], p, err, None, None, False),
            {"all": 0, "valid": 0},
        )


if __name__ == "__main__":
    unittest.main()
