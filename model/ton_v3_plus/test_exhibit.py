"""One immutable example with two independent cutoffs and delayed settlement."""

import tempfile
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tonml.core import read

from . import cli, exhibit, exhibit_pin, exhibit_source


class ExhibitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = read(exhibit.OUT / "input.json", exhibit_pin.INPUT)

    def test_scored_before_outcome(self):
        order = []

        def observe_read(path, pin=None):
            order.append(path.name)
            return read(path, pin)

        score = exhibit._evaluate

        def observe_evaluation(inputs, **opts):
            self.assertEqual(inputs.keys(), {"first", "second"})
            self.assertEqual(inputs["second"].keys(), {"launch", "events"})
            result = score(inputs, **opts)
            order.append("scored")
            return result

        with (
            patch.object(exhibit, "read", observe_read),
            patch.object(exhibit, "_evaluate", observe_evaluation),
        ):
            q = exhibit.run()
        self.assertEqual(order, ["input.json", "scored", "observed.json"])
        self.assertNotIn("positive_breakdown", q)
        self.assertTrue(q["original_forecasts_reproduced"])
        self.assertEqual(q["policy"]["state"], "skip")
        self.assertEqual(q["policy_source"], "v3")
        self.assertEqual(q["network_requests"], 0)
        self.assertFalse(q["execution_allowed"] or q["trading_signal"])
        self.assertFalse(q["fresh_timestamp"] or q["delivery_proves_completeness"])
        self.assertEqual(q["simulation"]["real_orders"], 0)
        self.assertEqual(q["first_clock"], [15, 20, 80])
        self.assertEqual(q["second_clock"], [80, 85, 245])
        self.assertEqual(len(q["by_nanoton"]), 4)
        self.assertFalse(q["by_nanoton"]["100000000"]["first"]["marginals_consistent"])
        text = "\n".join(exhibit.describe(q))
        self.assertIn("Прочерк", text)
        self.assertIn("Ордеров нет", text)
        self.assertIn("—", text)
        self.assertIn("skip", text)

    def test_explanation(self):
        self.assertTrue(cli.parse(["--mvp", "--explain", "--json"]).explain)
        order = []
        from . import exhibit_trace

        original = exhibit_trace.components

        def inspect(model, view, row):
            self.assertEqual(view, self.doc["inputs"]["first"])
            self.assertNotIn("simulation", row)
            result = original(model, view, row)
            order.append("components")
            damaged = deepcopy(row)
            damaged["v3_plus"]["by_nanoton"]["1000000000"]["p_stressed_positive"] += (
                0.0001
            )
            with self.assertRaisesRegex(ValueError, "Wrong blend"):
                original(model, view, damaged)
            return result

        def inspect_read(path, pin=None):
            order.append(path.name)
            return read(path, pin)

        with (
            patch.object(exhibit_trace, "components", inspect),
            patch.object(exhibit, "read", inspect_read),
        ):
            q = exhibit.run(explain=True)
        self.assertEqual(order, ["input.json", "components", "observed.json"])
        txt = "\n".join(exhibit.describe(q))
        trace = q["positive_breakdown"]
        self.assertFalse(trace["used_in_policy"])
        self.assertEqual(
            trace["weights"], {"v3": 0.25, "genesis": 0.375, "returns": 0.375}
        )
        self.assertEqual(trace["trees"], {"genesis": 96, "returns": 96})
        self.assertEqual(trace["features"], {"genesis": 467, "returns": 356})
        self.assertEqual(trace["best_eligible_for_comparison_nanoton"], 2_000_000_000)
        for k, r in trace["by_nanoton"].items():
            terms = r["components"]
            combined = (
                terms["v3"] * 0.25 + terms["returns"] * 0.375 + terms["genesis"] * 0.375
            )
            self.assertAlmostEqual(
                combined, q["by_nanoton"][k]["first"]["p_positive"], places=14
            )
            self.assertAlmostEqual(
                r["selection_roi"], q["by_nanoton"][k]["first"]["mean_v3"]
            )
            self.assertLess(r["selection_roi"], 0.0)
            self.assertEqual(r["displayable"], k != "100000000")
        self.assertTrue(trace["by_nanoton"]["100000000"]["robust_exceeds_positive"])
        self.assertIn("0.8355%", txt)
        self.assertNotIn("0.1893%", txt)
        self.assertIn("Хоукса", txt)
        del q["positive_breakdown"]
        self.assertEqual(q, exhibit.run())

    def test_receipt_monotonicity_age_and_budget(self):
        self.assertEqual(
            exhibit._confirm(self.doc), {"first": 17.689489, "second": 83.070308}
        )
        for key, age in (("first", 15), ("second", 80)):
            t = (self.doc["t0"] + age) * 10**9
            for field, value in [
                ("asked", t - 1),
                ("received", t),
                ("sequence", 0),
                ("published", t + 5_000_000_000),
                ("inference_ns", 40_000_001),
                ("time_from_activation", 0),
                ("original_page", "0" * 64),
            ]:
                with self.subTest(key=key, field=field):
                    doc = deepcopy(self.doc)
                    doc["receipts"][key][1][field] = value
                    with self.assertRaises(ValueError):
                        exhibit._confirm(doc)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for name in ("input.json", "first.bin", "second.bin", "factory.bin"):
                (out / name).write_bytes((exhibit.OUT / name).read_bytes())
            with patch.object(exhibit, "OUT", out):
                (out / "first.bin").write_bytes((out / "factory.bin").read_bytes())
                with self.assertRaisesRegex(ValueError, "Public inputs"):
                    exhibit.run()
                with (
                    patch.object(exhibit_source, "OUT", out),
                    self.assertRaisesRegex(ValueError, "Changed raw sample"),
                ):
                    exhibit_source.verify_inputs(exhibit_pin.INPUT)
                (out / "input.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    exhibit.run()

    def test_incompatible_modes_and_metadata(self):
        self.assertTrue(cli.parse(["--json", "--mvp"]).mvp)
        for option in (
            "--field",
            "--dual",
            "--distribution",
            "--report",
            "--grid",
            "--demo",
            "--cash",
            "--second",
        ):
            with (
                self.subTest(option=option),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.parse(["--mvp", option])
        for a, b in [(False, 0), (float("nan"), 0.1), ({"x": 1}, {"y": 1}), ([0], [])]:
            with self.assertRaises(ValueError):
                exhibit._match(a, b)

    def test_both_intervals_are_half_open(self):
        raw = self.doc["inputs"]
        t = self.doc["t0"]
        self.assertEqual(raw["first"]["prefix"]["through_utc_exclusive"], t + 15)
        self.assertTrue(
            all(t <= r["event_utc"] < t + 80 for r in raw["second"]["events"])
        )
        self.assertNotIn("simulation", self.doc)
        self.assertNotIn("outcomes", self.doc)
