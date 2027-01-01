"""Ordinary cash probabilities are coherent without imposing false nominal identities."""

import contextlib
import io
import math
import unittest
from unittest.mock import patch

from tonml.core import read

from . import cash_curve as curve
from . import cash_data, cash_view, cli, partition, portable


class CashTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = cash_data.load()
        cls.rates = [0.05, 0.08, 0.10, 0.53, 0.08, 0.09, 0.07]

    def test_atom_reweighting(self):
        for size in partition.SIZES:
            table = self.bundle[1][str(size)]
            for fee in (25, 300, 777):
                d = table.distribution(fee, self.rates, 0.27, 0.11)
                self.assertAlmostEqual(d.above(-size - curve.COST), 1.0)
                self.assertAlmostEqual(1 - d.above(-size // 5 + 1), 0.27)
                self.assertAlmostEqual(d.above(1), 0.11)
                self.assertEqual(d.above(size + 1), 0.0)
                self.assertLessEqual(d.unknown, 0.27 + 1e-14)
                self.assertLessEqual(d.miss, 0.62 + 1e-14)
                self.assertLessEqual(d.above(size // 5), 0.11 + 1e-14)
                for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
                    at = d.quantile(q)
                    self.assertLessEqual(1 - d.above(at), q + 1e-12)
                    self.assertGreaterEqual(1 - d.above(at + 1), q - 1e-12)
                x = table.forecast(fee, self.rates, 0.27, 0.11, 2000)
                self.assertEqual(x["p_reach_net"], x["p_net20"])
                self.assertEqual(x["same_fee_n"] == 0, fee == 777)
                self.assertLessEqual(x["same_fee_hits"], x["training_hits"])

    def test_bad_cases(self):
        table = self.bundle[1]["100000000"]
        for risk, plus in ((0.8, 0.4), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)):
            band = curve.masses(risk, plus)
            self.assertAlmostEqual(math.fsum(band), 1.0)
            d = table.distribution(300, self.rates, risk, plus)
            self.assertTrue(-1.17 <= d.mean <= 1.0)
            self.assertLessEqual(d.quantile(0.1), d.quantile(0.9))
        for value in (1.01, -0.01, math.nan, math.inf):
            with self.assertRaises(ValueError):
                curve.masses(value, 0.5)
        for value in (1.25, 10001, -10001, False):
            with self.assertRaises(ValueError):
                table.forecast(300, self.rates, 0.2, 0.3, value)
        with self.assertRaises(ValueError):
            table.distribution(300, [1.0 / 8] * 7, 0.1, 0.2)

    def test_ordinary_status_need_not_match_nominal(self):
        _, data = cash_data.model()
        items = [p for arr in data.values() for p in arr]
        self.assertEqual(sum(v[1] >= 5 and v[3] == 1 for v in items), 4)
        self.assertEqual(sum(v[1] == 0 and v[3] == 1 for v in items), 12)
        self.assertEqual(sum(v[3] == 1 for v in items), 734)
        self.assertEqual(sum(v[3] == 0 for v in items), 3954)

    def test_provenance(self):
        doc = cash_view.report()
        self.assertLess(
            doc["rolling"]["statistics"]["all"]["comparisons"]["vs_fee_crps"]["delta"],
            0,
        )
        self.assertGreater(
            doc["late"]["statistics"]["all"]["comparisons"]["vs_v3_mean"]["delta"], 0
        )
        self.assertFalse(doc["promotion"] or doc["execution_allowed"])
        spec = read(cash_data.OUT / "design.json", curve.PLAN)
        self.assertLess(self.bundle[0]["time_ns"], spec["future"]["start"] * 10**9)

    def test_presenter(self):
        opts = cli.parse(["--cash", "--target-pct", "0"])
        self.assertEqual(opts.target_pct, 0)
        for args in (
            ["--grid"],
            ["--observe", "tmp"],
            ["--report", "--target-pct", "5"],
            ["--case", "23"],
            ["--explain"],
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.parse(["--cash", *args])
        rows = cash_view.Predictor(preload=False, target=500).demo()
        self.assertEqual(len(rows), 4)
        self.assertIn("≥+5%", "\n".join(cash_view.describe(rows)))
        for row in rows:
            self.assertEqual(row["v3_plus"]["policy"], row["v3"]["policy"])
            if row["profiles"] is None:
                self.assertIsNone(row.get("cash15"))
                continue
            doc = row["cash15"]
            self.assertFalse(doc["weights_precede_launch"] or doc["execution_allowed"])
            for k, value in doc["by_nanoton"].items():
                if value:
                    self.assertLessEqual(value["p_net20"], value["p_reach_net"] + 1e-12)
                    self.assertAlmostEqual(
                        value["p_positive"],
                        row["v3_plus"]["by_nanoton"][k]["p_stressed_positive"],
                    )

    def test_late_hidden(self):
        session = object.__new__(cash_view.Session)
        session._model = None
        raw = {"over_budget": True, "cash15": {"a": 1}}
        with (
            patch.object(cash_view.journal, "timed", return_value=raw),
            patch.object(portable, "timeout", return_value=raw),
        ):
            self.assertIsNone(session([])["cash15"])


if __name__ == "__main__":
    unittest.main()
