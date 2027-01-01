"""Portable checks of the example, timing display and payoff illustration."""

import contextlib
import io
import unittest

from . import cli, explain, portable, recording


class Presentation(unittest.TestCase):
    def test_delivery_counter(self):
        from . import field_view

        one = {"token": "first", "states": {"seen": True, "inside": False}}
        two = {"token": "second", "states": {"seen": True, "inside": True}}
        _, report = field_view.aggregate([one, two], "states")
        self.assertEqual(report, {"seen": 2, "inside": 1})
        with self.assertRaises(ValueError):
            field_view.aggregate([one, one], "states")
        with self.assertRaises(ValueError):
            field_view.aggregate([{"token": "first", "states": {"seen": 2}}], "states")

    def test_cash_flags_original_coverage(self):
        from . import cash_view

        rows = cash_view.Predictor(preload=False).demo()
        item = next(row for row in rows if row["cash15"])
        item["v3_plus"]["diagnostics"]["coverage_warning"] = "unsupported_early_claim"
        self.assertIn(
            cli.WARN["unsupported_early_claim"], "\n".join(cash_view.describe([item]))
        )

    def test_closed_field_view(self):
        from . import field_view

        q = field_view.report()
        self.assertFalse(q["execution_allowed"])
        self.assertFalse(q["training"])
        if q["ready"]:
            self.assertEqual(len(q["original"]["slots"]), 5)
            self.assertEqual(len(q["extension"]["slots"]), 1)
            self.assertEqual(q["original"]["end_exclusive"], q["extension"]["start"])
            self.assertIn("шестой час", "\n".join(field_view.describe(q)))
        else:
            self.assertIn("пока не закрыта", "\n".join(field_view.describe(q)))

    def test_later_archive_is_separate(self):
        report = cli.report()
        later = report["post_cutoff_replay"]
        stats = later["statistics"]
        self.assertEqual(later["version"], report["stamp"])
        self.assertEqual(sum(later["sources"].values()), 503)
        self.assertEqual((stats["n"], stats["active"]), (503, 502))
        self.assertEqual((stats["after_weights"], stats["plus"]["selected"]), (0, 0))
        self.assertGreater(
            stats["plus"]["loss"]["positive"], stats["v3"]["loss"]["positive"]
        )
        self.assertIn("+2.87%", "\n".join(cli.describe_report(report)))

    def test_curve_parity(self):
        full = explain.ExplainPredictor(preload=False)
        old = portable.Predictor(preload=False)
        rows = full.demo()
        shown = 0
        for a, b in zip(rows, old.demo(), strict=True):
            info = a["v3_plus"].pop("scenario", None)
            self.assertEqual(a, b)
            if info:
                self.assertFalse(info["used_in_policy"])
                shown += 1
                for item in info["by_nanoton"].values():
                    basic = item["required_payment_nanoton"]
                    stress = item["required_payment_stress_nanoton"]
                    if stress is not None:
                        self.assertGreaterEqual(stress, basic)
        self.assertGreater(shown, 0)

    def test_recorded(self):
        q = recording.read_example()
        self.assertFalse(q["recomputed"] or q["execution_allowed"])
        self.assertTrue(q["recorded"])
        self.assertTrue(
            any(r["confirmed_by_close"] and r["before_entry"] for r in q["reads"])
        )
        self.assertTrue(
            all(r["row"]["v3_plus"]["weights_precede_launch"] for r in q["reads"])
        )
        self.assertIn("Реальный журнал", "\n".join(recording.describe(q)))

    def test_cases(self):
        for i in [1, 97, 323]:
            x = cli.cases(i)
            panel = explain.case(x)
            self.assertFalse(panel["execution_allowed"])
            self.assertEqual(panel["fee_bps"], x["fee_bps"])
            self.assertTrue(x["by_nanoton"].keys() <= panel["by_nanoton"].keys())
        with self.assertRaises(ValueError):
            cli.cases(0)
        with self.assertRaises(ValueError):
            cli.cases(324)

    def test_display_mask(self):
        item = cli.cases(1)["by_nanoton"]
        one = next(iter(item.values()))
        one["marginals_consistent"] = False
        one["p_stressed_positive"] = 0.131313
        view = "\n".join(cli.figures(item))
        self.assertNotIn("13.13%", view)
        self.assertIn("Прочерк", view)

    def test_options(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.parse(["--recorded", "--explain"])

    def test_unreachable(self):
        for i in [93, 109]:
            rows = list(explain.show(explain.case(cli.cases(i))))
            self.assertTrue(any("нет порога" in q for q in rows))
            self.assertTrue(any("до миграции" in q for q in rows))
