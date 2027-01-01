"""The probability a user sees must be compared with the same event."""

import math
import unittest

from . import cli
from . import reliability as r


class ReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = r.report()

    def test_closed_left_even_when_rounded(self):
        for i, b in enumerate(r.BREAKS):
            self.assertEqual(r.band(math.nextafter(b, 0)), i)
            self.assertEqual(r.band(b), i + 1)
        self.assertEqual(r.band(0), 0)
        self.assertEqual(r.band(1), len(r.BREAKS))
        for bad in (-1, 1.1, True, math.nan, math.inf, "0.1"):
            with self.assertRaises(ValueError):
                r.band(bad)

    def test_hidden_and_empty(self):
        q = r.table([(0.1, -0.5, False)])
        self.assertEqual(q["hidden_inconsistent"], 1)
        self.assertEqual(q["all"]["n"], 1)
        self.assertIsNone(q["ece"])
        self.assertTrue(all(b["observed"] is None and not b["n"] for b in q["bins"]))
        self.assertEqual(q["displayed"]["n"], 0)
        m = r.table([(0, 0.0, True), (0.01, 0.05, True), (1, -1.02, True)])
        self.assertEqual(m["displayed"]["n"], 3)
        self.assertEqual(m["displayed"]["positive"], 1)
        self.assertAlmostEqual(m["ece"], 1.99 / 3)
        self.assertEqual(m["bins"][0]["observed"], 0.0)
        self.assertEqual(m["bins"][1]["observed"], 1.0)
        self.assertEqual(m["bins"][-1]["observed"], 0.0)

    def test_common_and_masked_population(self):
        for age, n, counts in (
            ("age15", 502, [1, 8, 11, 11]),
            ("age80", 606, [3, 12, 12, 13]),
        ):
            for stake, hits in zip(r.SIZES, counts, strict=True):
                item = self.q[age][stake]
                self.assertEqual(item["all"]["n"], n)
                self.assertEqual(item["all"]["positive"], hits)
                self.assertEqual(
                    item["hidden_inconsistent"],
                    129 if (age, stake) == ("age15", "100000000") else 0,
                )
                self.assertEqual(
                    sum(b["n"] for b in item["bins"]) + item["hidden_inconsistent"], n
                )
                self.assertAlmostEqual(
                    sum(b["brier"] * b["n"] for b in item["bins"] if b["n"]),
                    item["displayed"]["brier"] * item["displayed"]["n"],
                )

    def test_economics(self):
        p = self.q["age80"]["1000000000"]["bins"][4]
        self.assertEqual((p["n"], p["positive"]), (9, 3))
        self.assertLess(p["mean_capped_roi"], 0.0)
        self.assertAlmostEqual(
            self.q["age80"]["1000000000"]["all"]["brier"], 0.01846479, places=7
        )
        self.assertIn("нет примеров", "\n".join(r.describe(self.q)))

    def test_average_precision_ties_and_missing(self):
        tied = [(0.7, True), (0.7, False), (0.15, False), (0.1, True)]
        self.assertAlmostEqual(r.ap(tied), 0.5)
        self.assertEqual(r.ap(tied), r.ap(list(reversed(tied))))
        self.assertIsNone(r.ap([(0.0, False)]))
        self.assertAlmostEqual(r.ap([(0.7, True), (0.6, False), (0.2, True)]), 5 / 6)
        self.assertAlmostEqual(r.ap([(0.2, True)]), 1.0)
        self.assertIsNone(r.skill([(0.1, -0.5, 0.0)], 1)["brier_skill"])

    def test_historical_references(self):
        from tonml.core import read

        cash = read(r.HOME / "cash15/late_report.json")["statistics"]
        grid = read(r.HOME / "ordinal/partition/report.json")["modes"]["pre_entry"][
            "losses"
        ]["positive"]
        for stake in r.SIZES:
            a = self.q["age15"][stake]["skill"]
            b = self.q["age80"][stake]["skill"]
            self.assertLess(a["brier_skill"], 0)
            self.assertGreater(b["brier_skill"], 0)
            self.assertAlmostEqual(
                a["reference_brier"], cash["size_" + stake]["models"]["fee"]["positive"]
            )
            self.assertAlmostEqual(b["reference_ap"], b["observed"])
            for clock, z in (("age15", a), ("age80", b)):
                sample = self.q[clock][stake]["all"]
                self.assertEqual(sample["n"], z["n"])
                self.assertAlmostEqual(sample["brier"], z["model_brier"])
                self.assertAlmostEqual(sample["observed"], z["always_zero_brier"])
                self.assertAlmostEqual(
                    z["brier_skill"], 1 - z["model_brier"] / z["reference_brier"]
                )
        self.assertAlmostEqual(
            sum(self.q["age80"][k]["skill"]["model_brier"] for k in r.SIZES) / 4,
            grid["projected"],
        )
        self.assertAlmostEqual(
            self.q["age15"]["1000000000"]["skill"]["reference_brier"], 0.02146065431052
        )
        self.assertAlmostEqual(
            self.q["age80"]["1000000000"]["skill"]["average_precision"],
            0.13782,
            places=5,
        )

    def test_conditional_clocks(self):
        comparison = self.q["matched"]
        self.assertEqual(comparison["clock"], [85, 245])
        self.assertFalse(comparison["early_cohort_known_at_15"])
        self.assertEqual(
            comparison["same_tape"] + comparison["more_trades"], comparison["n"]
        )
        for k in r.SIZES:
            self.assertAlmostEqual(
                comparison["arms"]["grid80"]["by_nanoton"][k]["brier"],
                self.q["age80"][k]["all"]["brier"],
            )
        self.assertIn("Определена".lower(), " ".join(r.describe(self.q)))

    def test_mode(self):
        a = cli.parse(["--report", "--explain", "--json"])
        self.assertTrue(a.explain and a.report and a.json)
        self.assertFalse(a.grid)
        self.assertFalse(
            self.q["trading_signal"]
            or self.q["execution_allowed"]
            or self.q["used_in_policy"]
        )
        self.assertTrue(self.q["descriptive_only"])


if __name__ == "__main__":
    unittest.main()
