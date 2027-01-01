"""Portable consistency tests. Pure Python inference, no network."""

import contextlib
import io
import unittest
from unittest.mock import patch

from tonml.core import read

from . import cli, distribution_replay, partition, quantiles, second, second_view
from . import distribution_view as view


class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = distribution_replay.load()
        cls.input = read(second.T / "examples.json", second_view.verify()["examples"])[
            1
        ]

    def test_integer_thresholds_and_cli(self):
        for text, expected in [
            ("20", 2000),
            ("-0,05", -5),
            ("0", 0),
            ("+99.99", 9999),
            ("-100", -10000),
        ]:
            self.assertEqual(view.basis_points(text), expected)
        for text in ("NaN", "--20", "-101", "1e-2", "100.01", "34.567", ""):
            with self.assertRaises(ValueError):
                view.basis_points(text)
        for args in (
            ["--grid", "--distribution"],
            ["--distribution", "--second"],
            ["--target-pct", "2"],
            ["--target-pct", "4", "--distribution", "--report"],
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.parse(args)

    def test_threshold_rare_and_unsupported(self):
        rows = view.demo(2000)
        self.assertEqual([x["reason"] for x in rows], [None, None, "other_fee"])
        for r in rows[:2]:
            self.assertFalse(
                r["execution_allowed"]
                or r["trading_signal"]
                or r["model_precedes_launch"]
            )
            self.assertTrue(r["research_only"])
            self.assertEqual(
                [v["observed_hits_in_training"] for v in r["by_nanoton"].values()],
                [2, 2, 2, 3],
            )
            for v in r["by_nanoton"].values():
                p = v["marginals"]
                self.assertLessEqual(v["worst_decile_mean"], v["q10"] + 1e-12)
                self.assertLessEqual(v["q10"], v["median"])
                self.assertLessEqual(v["median"], v["q90"])
                self.assertLessEqual(
                    v["chance_at_least_requested"], p["nominal20"] + 1e-12
                )
                self.assertAlmostEqual(
                    p["loss20"], p["loss_known_joint"] + p["unresolved"], places=12
                )
        extreme = view.demo(10000)
        self.assertTrue(all(x["boundary"] for x in extreme[0]["by_nanoton"].values()))
        self.assertIn("—*", "\n".join(view.describe(extreme, 10000)))

    def test_monotonic_and_invariant(self):
        previous = None
        for bps in (-10000, -2000, 0, 1, 1000, 2000, 10000):
            q = quantiles.evaluate(
                self.bundle, self.input["launch"], self.input["events"], bps
            )["by_nanoton"]
            for size in partition.SIZES:
                k = str(size)
                if previous is not None:
                    self.assertLessEqual(
                        q[k]["chance_at_least_requested"],
                        previous[k]["chance_at_least_requested"],
                    )
                    self.assertEqual(q[k]["marginals"], previous[k]["marginals"])
                    self.assertEqual(q[k]["mean_nt"], previous[k]["mean_nt"])
            previous = q

    def test_exact_quantile_tie(self):
        values = [[[i, 0]] for i in range(10)]
        q = quantiles.left_quantiles(list(range(10)), [0.1] * 10, values, 0, 1)
        self.assertEqual(q, {"q10": 0.0, "median": 4.0, "q90": 8.0})

    def test_timeout_removes_scores(self):
        query = quantiles.Session(self.bundle)
        with (
            patch.object(
                second,
                "ingest",
                return_value=(self.input["launch"], self.input["events"], {}),
            ),
            patch.object(quantiles.time, "perf_counter_ns", side_effect=[1, 40000002]),
        ):
            q = query.one(None, None)
        self.assertEqual(q["reason"], "local_timeout")
        self.assertIsNone(q["by_nanoton"])
        self.assertFalse("effective_launches" in q)

    def test_future_and_foreign(self):
        doc = self.input
        for delta in [
            {"account": "unrelated"},
            {"event_utc": doc["launch"]["activation_utc"] + 80},
        ]:
            tape = [*doc["events"], {**doc["events"][0], **delta}]
            with self.assertRaises(ValueError):
                quantiles.evaluate(self.bundle, doc["launch"], tape, 2000)

    def test_report_and_migration(self):
        q = view.report()
        self.assertFalse(q["execution_allowed"])
        self.assertLess(q["results"]["crps"]["difference"], 0)
        self.assertGreater(q["results"]["brier_vs_grid"]["difference"], 0)
        impact = cli.report()["migration_sensitivity"]
        self.assertEqual(impact["original"]["stop_case"], 93)
        self.assertEqual(impact["same_orders"]["stop_case"], 109)
        self.assertEqual(
            impact["same_orders"]["path"][:25], impact["original"]["path"][:25]
        )
        self.assertEqual(impact["case93"]["stressed_nt"], 43600741)
        self.assertEqual(impact["same_orders"]["end_nt"], 22343426697)
        self.assertFalse(impact["promotion"])


if __name__ == "__main__":
    unittest.main()
