"""Age-80 gap study: exact temporal partition, comparable targets and fallback."""

import math
import unittest

import numpy as np

from tonml.core import read

from . import entry_gap as eg
from . import entry_gap_audit as audit
from . import entry_gap_design as design
from . import route_audit


class EntryGap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle, _, _ = audit.prepare(True)
        cls.x, cls.tape, *_ = route_audit.history()

    def test_calendar(self):
        for t in (0, 79, 245):
            self.assertEqual(eg.group([(t, 0)]), 0)
        self.assertEqual(eg.group([(80, 0)]), 3)
        self.assertEqual(eg.group([(84, 1), (85, 1)]), 4)
        self.assertEqual(eg.group([(80, 2), (85, 1)]), 1)
        self.assertEqual(eg.group([(84, 0), (244, 0)]), 5)
        self.assertEqual(eg.group([(84, 2), (85, 1), (244, 0)]), 2)

    def test_zero_and_constant_intensities(self):
        def rule(hazard):
            return [hazard, [[0.0, 0.0, 0.0] for _ in range(80)]]

        a = eg.probabilities([rule(0)] * 5, [])
        np.testing.assert_array_equal(a, [1, 0, 0, 0, 0, 0])
        b = eg.probabilities(
            [rule(x) for x in (0.14, 0.33, 0.23, 0.47, 0.37)], [(1, 0)]
        )
        r = math.exp(-0.14)
        quiet = math.exp(-0.33)
        no_ext = math.exp(-0.23)
        post = np.array([quiet, no_ext - quiet, 1 - no_ext])
        np.testing.assert_allclose(b, np.r_[r * post, (1 - r) * post], atol=1e-14)
        with self.assertRaises(ValueError):
            eg.probabilities([rule(x) for x in (0.1, 0.1, 0.2, 0.3, 0.2)], [])

    def test_no_late_input(self):
        x = self.x[0]
        for extra in ([[80, 0]], [[1, 0], [0, 2]], [[82, 1]], [[7, 4]]):
            with self.assertRaises(ValueError):
                eg.predict(self.bundle, x, extra)

    def test_conservation(self):
        w = np.asarray([0.1, 0.4, 0.5])
        z, failed = eg.transport(w, np.array([0, 1, 1]), np.array([0.6, 0.4]))
        self.assertFalse(failed)
        np.testing.assert_allclose(z, [0.6, 0.4 * 4 / 9, 0.4 * 5 / 9])
        z, failed = eg.transport(w, np.array([0, 1, 1]), np.array([0.5, 0.4, 0.1]))
        self.assertTrue(failed)
        np.testing.assert_array_equal(z, w)

    def test_all_profiles_and_no_support(self):
        raw, _, failed = audit.prediction(self.bundle, self.x[:5], self.tape[:5])
        self.assertEqual(raw.shape, (5, 5, 4, 6))
        self.assertTrue((failed[:, 1] == 1).all())
        np.testing.assert_array_equal(raw[:, 1], raw[:, 3])
        self.assertTrue(
            (raw[:, :, :, 2] + raw[:, :, :, 0] + raw[:, :, :, 4] <= 1 + 1e-12).all()
        )
        empty = audit.prediction(self.bundle, [], [])
        self.assertEqual(audit.stats(self.bundle, empty, [], [], [], None)["n"], 0)
        report = read(design.REPORT)["metrics"]
        self.assertEqual(report["n"], 606)
        self.assertEqual(report["fallback"]["roles_and_gap"], 606)
        self.assertEqual(report["gap"]["process"]["actual_count"], 8)
        self.assertEqual(report["mismatches"]["miss_at_gap"], [6, 6, 6, 6])
        self.assertLess(report["paired_miss"]["difference"], 0.0)
        self.assertGreater(report["paired_miss"]["omit_best_ten"], 0.0)
        self.assertGreater(
            report["arms"]["gap"]["mean_brier"], report["arms"]["grid"]["mean_brier"]
        )
