"""Portable acceptance tests for the frozen V2 calculation. No external calls allowed."""

from __future__ import annotations

import gzip
import json
import math
import unittest
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ton_v2 import (
    api,
    cli,
    consistency,
    console,
    evidence,
    history,
    journal,
    kernel,
    provenance,
    release,
    reliability,
    replay,
    snapshot,
)
from ton_v2 import market as m
from ton_v2.evidence_pins import SAMPLE_PINS
from tonml.core import ROOT, TON, encode

RAW = find_spec("pytoniq_core") is not None
DEMO = ROOT / "ton_final_examples.jsonl"


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predict = release.load()
        cls.rows = cls.predict.demo()
        cls.view = release.rt.examples()[0]
        cls.bundle = cls.predict._bundle

    def test_acceptance(self):
        status = evidence.accept()
        self.assertTrue(status["ok"])
        self.assertEqual(status["paper_rows"], 26)
        self.assertEqual(status["v2_amounts_checked"], 12)
        self.assertFalse(status["execution_allowed"])

    def test_output_compatibility_and_invariants(self):
        control = release.ton_lite.load(experimental=True).demo()
        for item, old in zip(self.rows, control, strict=True):
            self.assertEqual({k: v for k, v in item.items() if k != "v2"}, old)
            self.assertFalse(item["execution_allowed"])
            self.assertFalse(item["trading_signal"])
            self.assertFalse(item["v2"]["weights_precede_launch"])
            self.assertFalse(item["v2"]["execution_allowed"])
            self.assertEqual(item["v2"]["sha256"], release.BUNDLE)
            if item["profiles"] is None:
                self.assertIsNone(item["v2"]["by_nanoton"])
                self.assertEqual(item["v2"]["policy"]["state"], "abstain")
                self.assertNotIn("experimental_loss20", item)
                continue
            for key, res in item["v2"]["by_nanoton"].items():
                self.assertTrue(0 < res["p_stressed_loss20"] < 1)
                amount = int(key)
                self.assertEqual(amount, res["stake_nanoton"])
                roi = res["expected_capped_roi"]
                self.assertTrue(-1.0 - kernel.e.COST / amount <= roi <= 1.0)
                self.assertAlmostEqual(
                    roi * amount / TON, res["expected_capped_pnl_ton"]
                )
                self.assertAlmostEqual(roi, math.fsum(res["roi_components"].values()))
                self.assertAlmostEqual(
                    1.0, sum(item["profiles"][key]["events"].values())
                )

    def test_external_modification_cannot_change_other_answers(self):
        a = self.predict.demo()[0]
        a["v2"]["conditions"]["amounts"].clear()
        a["v2"]["by_nanoton"][m.KEYS[1]]["expected_capped_roi"] = 999.0
        self.assertEqual(self.predict.demo()[0], self.rows[0])

    def test_explain_cases_before_outcome(self):
        ledger = evidence.card()["ledger"]
        cases = history.selected(ledger)
        self.assertEqual(len(cases), 26)
        for case in cases:
            stake = str(case["decision"]["stake_nanoton"])
            p = case["profiles"][stake]
            self.assertAlmostEqual(
                math.fsum(p["roi_components"].values()), p["expected_capped_roi"]
            )
            short = "\n".join(history.present(case))
            long = "\n".join(history.present(case, explain=True))
            self.assertNotIn("Как получилась", short)
            self.assertLess(
                long.index("Как получилась"), long.index("Результат симуляции")
            )
            self.assertIn(f"{p['expected_capped_pnl_ton']:+.6f} TON", long)

    def test_reliability_boundaries(self):
        rows = [(v, 0.0, 1, 0) for v in (-0.01, 0.0, 0.001, 0.05, 0.1)]
        blob = reliability.group(rows, (0.0, 0.05, 0.1), positive_side=True)
        self.assertEqual([b["n"] for b in blob["bins"]], [2, 1, 1, 1])
        self.assertEqual(blob["bins"][0]["largest_owner"], 2)
        self.assertEqual(reliability.group([], ())["weighted_abs_gap"], None)

    def test_reliability_independent_npz_reference(self):
        # Independently computed from the saved OOF matrix, no numpy required to replay.
        doc = reliability.report()
        self.assertEqual(doc["best_roi"]["n"], 7072)
        matched = doc["sizing"]
        self.assertEqual(matched["kept"], 323)
        self.assertEqual(
            [matched["selected_by_amount"].get(a, 0) for a in m.KEYS], [0, 1, 60, 262]
        )
        self.assertEqual(
            [matched["fixed"][a]["positive"] for a in m.KEYS], [99, 125, 129, 127]
        )
        pair = matched["paired_vs_largest"]
        self.assertAlmostEqual(pair["roi_diff"], -0.0010179808405572763)
        self.assertEqual((pair["better"], pair["worse"], pair["tied"]), (1, 57, 265))
        self.assertEqual(pair["by_issuer"]["groups"], 57)
        self.assertLess(pair["by_week"]["interval"][1], 0)
        groups = doc["segments"]
        self.assertEqual(groups["new"]["watch"], 138)
        self.assertEqual(groups["new"]["won"], 61)
        self.assertEqual(groups["december_new"]["won"], 0)
        self.assertEqual(groups["idle"]["watch"], 0)
        self.assertEqual(groups["idle"]["eligible"], 821)
        self.assertEqual(groups["idle"]["known_positive"], 17)
        for metric in ("brier", "mse"):
            self.assertLess(groups["new"][metric], groups["new"][metric + "_base"])
        self.assertAlmostEqual(
            groups["all"]["brier"], evidence.card()["development"]["risk"]
        )
        for key, count, positive, realized in (
            ("best_roi", 323, 127, 0.10447610360681114),
            ("december_best_roi", 13, 3, 0.10448640576923077),
        ):
            (watched,) = doc[key]["watch"]
            self.assertEqual((watched["n"], watched["positive"]), (count, positive))
            self.assertAlmostEqual(watched["realized"], realized, places=11)
        for key, expected in zip(
            m.KEYS,
            (
                0.015730424574491503,
                0.011096495167749333,
                0.00935434528160583,
                0.011247471285504778,
            ),
            strict=True,
        ):
            self.assertAlmostEqual(
                doc["loss20_by_nanoton"][key]["weighted_abs_gap"], expected, places=10
            )
        self.assertIn("Все отмеченные", "\n".join(reliability.human(doc)))

    def test_proof_links_to_observations(self):
        card = evidence.card()
        proof = provenance.receipt("after_freeze", card, self.predict.issued_ns)
        self.assertFalse(proof["external_timestamp"])
        self.assertEqual(proof["n"], 4)
        self.assertLess(proof["input_transfer"]["end_ns"], proof["forecasts_ns"])
        self.assertLess(proof["forecasts_ns"], proof["outcome_transfer"]["start_ns"])
        doc = deepcopy(card)
        doc["audit"]["after_freeze"]["nominated"] = 1
        with self.assertRaises(ValueError):
            provenance.receipt("after_freeze", doc, self.predict.issued_ns)

    def test_reject_too_early_or_different_receipt(self):
        q = {
            "commitment_sha256": "sealed",
            "start_ns": 15,
            "finished_ns": 24,
            "seq": 1,
            "http": 200,
            "status": "stored",
        }
        verified = provenance.timing([q], 15, 25, "sealed")
        self.assertEqual(verified["requests"], 1)
        for edit in (
            {"start_ns": 14},
            {"finished_ns": 26},
            {"commitment_sha256": None},
            {"seq": 2},
            {"http": 429},
        ):
            with self.assertRaises(ValueError):
                provenance.timing([{**q, **edit}], 15, 25, "sealed")

    def test_role_pin(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp).resolve() / "untrusted.gz"
            file.write_bytes(b"bad data")
            with patch.object(release, "MEMORY", file), self.assertRaises(ValueError):
                release.load()

    def test_payload_pin(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp).resolve() / "bundle.json"
            file.write_bytes(release.BUNDLE_FILE.read_bytes() + b" ")
            with (
                patch.object(release, "BUNDLE_FILE", file),
                self.assertRaises(ValueError),
            ):
                release.load()

    def test_clock(self):
        with (
            patch.object(
                release.time, "time_ns", return_value=self.bundle["issued_ns"] - 1
            ),
            self.assertRaises(ValueError),
        ):
            release.load()
        px = deepcopy(self.view["prefix"])
        px["launch"]["activation_utc"] = kernel.CUTOFF - 1
        with self.assertRaises(ValueError):
            kernel.estimate(
                self.bundle["models"], self.predict._roles, px, self.rows[0]["profiles"]
            )

    def test_extra_second(self):
        px = deepcopy(self.view["prefix"])
        px["through_utc_exclusive"] += 1
        with self.assertRaises(ValueError):
            m.actors(px)
        px["through_utc_exclusive"] -= 1
        px["events"] = [
            {"trader": "A", "event_utc": px["through_utc_exclusive"], "side": "buy"}
        ]
        with self.assertRaises(ValueError):
            m.actors(px)

    def test_role_does_not_see_future(self):
        role = [4, 100, 1, 1, 1, 1, 0, 1, 1]
        self.assertEqual(m.memory(role, 100)[0], 1.0)
        with self.assertRaises(ValueError):
            m.memory(role, 99)

    def test_no_score_for_closed_amount(self):
        for state in ("blocked", "unavailable"):
            closed = {
                key: {"stake_nanoton": int(key), "status": state, "events": None}
                for key in m.KEYS
            }
            x, q = kernel.estimate(
                self.bundle["models"], self.predict._roles, self.view["prefix"], closed
            )
            self.assertEqual(q["state"], "abstain")
            self.assertTrue(all(v is None for v in x.values()))

    def test_contradictory_amount_excluded(self):
        lo, hi = consistency.limits(-0.50, 0.01, m.SIZES[0])
        self.assertGreater(lo, hi)
        scores = {
            "a": {"stake_nanoton": 200, "expected_capped_roi": 0.4, "coherent": False},
            "b": {"stake_nanoton": 100, "expected_capped_roi": 0.01, "coherent": True},
        }
        self.assertEqual(kernel.decision(scores)["stake_nanoton"], 100)
        scores["b"]["expected_capped_roi"] = 0.0
        self.assertEqual(kernel.decision(scores)["state"], "skip")

    def test_ties_and_zero(self):
        scores = {
            key: {
                "stake_nanoton": int(key),
                "expected_capped_roi": 0.02,
                "coherent": True,
            }
            for key in reversed(m.KEYS)
        }
        self.assertEqual(kernel.decision(scores)["stake_nanoton"], m.SIZES[0])
        for row in scores.values():
            row["expected_capped_roi"] = 0.0
        self.assertEqual(kernel.decision(scores)["state"], "skip")
        self.assertIsNone(kernel.decision(scores)["stake_nanoton"])

    def test_timeout(self):
        item = deepcopy(self.rows[0])
        item["v2"]["policy"] = {
            "state": "watch",
            "stake_nanoton": TON,
            "reason": "positive_estimate",
        }
        on = journal.attach(item, 40_000_000)
        self.assertEqual(on["v2"]["policy"]["state"], "watch")
        delayed = journal.attach(item, 40_000_001)
        self.assertTrue(delayed["over_budget"])
        self.assertEqual(delayed["v2"]["policy"]["reason"], "local_timeout")
        self.assertEqual(delayed["v2"]["policy"]["state"], "abstain")
        self.assertIsNone(delayed["v2"]["policy"]["stake_nanoton"])
        self.assertEqual(item["v2"]["policy"]["state"], "watch")

    def test_console(self):
        self.assertIn("ПРОПУСК", "\n".join(console.human(self.rows[0], True)))
        self.assertIn("НЕТ РЕШЕНИЯ", "\n".join(console.human(self.rows[2], True)))
        self.assertTrue(cli.settings(["--case", "26"]).case == 26)


class Historical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.card = evidence.card()

    def test_ledger_real_attempts(self):
        rows = self.card["ledger"]
        cases = history.selected(rows)
        self.assertEqual(len(cases), 26)
        self.assertTrue(
            all(
                r["decision"]["state"] == "watch"
                and r["cut"] < r["t0"]
                and not r["execution_allowed"]
                for r in cases
            )
        )
        self.assertTrue(cases[0]["pnl"] > 0)
        self.assertEqual(cases[-1]["outcome"], "unknown")
        self.assertEqual(
            cases[-1]["pnl"], -cases[-1]["decision"]["stake_nanoton"] - kernel.e.COST
        )

    def test_unknown_stops_in_both_paths(self):
        ledger = self.card["ledger"]
        broken = deepcopy(ledger)
        broken[-1]["pnl"] = 0
        with self.assertRaises(ValueError):
            evidence.check_ledger(broken, self.card["cash_paper"])
        with self.assertRaises(ValueError):
            evidence.check_ledger(ledger + [ledger[0]], self.card["cash_paper"])

    def test_duplicate_issuer_and_busy(self):
        def offer(i, t, issuer, score):
            return {
                "token": str(i),
                "issuer": issuer,
                "stake": TON,
                "t0": t,
                "roi": score,
            }

        rows = [
            offer(0, 100, 1, 0.09),
            offer(1, 101, 2, 0.08),
            offer(2, 1250, 1, 0.07),
            offer(3, 1400, 2, 0.05),
            offer(4, 4000, 3, 0.1),
        ]
        truth = {str(i): {str(TON): [3, -1000, 2]} for i in range(5)}
        truth["3"][str(TON)] = [1, -TON - kernel.e.COST, 1]
        ledger, skips = history.simulate(rows, truth)
        self.assertEqual([z["token"] for z in ledger], ["0", "3"])
        self.assertEqual(skips, {"reserved": 1, "issuer_limit": 1, "unknown_halt": 1})

    def test_stale_checkpoint(self):
        first = self.card["ledger"][0]["token"]
        doc = history.payload("examples")[first]
        cut = history.payload("folds")[str(doc["input"]["cut"])]
        cut["last"] = cut["cut"] + 1
        with self.assertRaises(ValueError):
            history.forward(doc["input"], cut)

    def test_scorecard_is_not_a_profit_claim(self):
        report = self.card
        self.assertFalse(report["execution_allowed"])
        self.assertEqual(report["audit"]["prior"]["launches"], 229)
        self.assertEqual(report["audit"]["later"]["launches"], 99)
        self.assertEqual(report["audit"]["later"]["nominated"], 0)
        self.assertFalse(report["challenger"]["accepted"])
        self.assertLess(
            report["development"]["risk"], report["development"]["risk_base"]
        )
        self.assertLess(report["development"]["roi"], report["development"]["roi_base"])

    def test_end_to_end_fold_replay(self):
        report = history.checked(self.card)
        self.assertEqual(report["profiles"], 30937)
        self.assertEqual(report["offers"], 323)
        self.assertEqual(report["positive"], 127)
        self.assertEqual(report["nominal"], 94)


class Journals(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "test.log"
        self.model = release.load()
        self.one = self.model.demo()[0]

    def make(self, rows):
        with journal.Journal(self.path) as out:
            for row in rows:
                out.add(journal.message(row))
        return out.footer

    def test_rolling_hash_and_duplicates(self):
        footer = self.make([self.one, self.one])
        r = journal.inspect(self.path, footer)
        self.assertEqual(r["duplicates"], 1)
        self.assertEqual(r["unique_launches"], 1)
        self.assertTrue(r["receipt_checked"])
        self.assertFalse(r["execution_allowed"])
        with self.assertRaises(ValueError):
            journal.inspect(self.path, "f" * 64)
        with self.assertRaises(FileExistsError):
            self.make([self.one])

    def test_clock_window_and_replays(self):
        t = self.one["t0"] * 10**9
        stamps = [15 * 10**9 - 1, 15 * 10**9, 20 * 10**9 - 1, 20 * 10**9, 18 * 10**9]
        with journal.Journal(self.path) as out:
            for ix, ns in enumerate(stamps):
                row = {
                    **journal.message(self.one),
                    "recorded_ns": t + ns,
                    "token_sha256": format(ix if ix < 4 else 3, "064x"),
                    "trades": ix if ix < 4 else 3,
                }
                out.add(row)
        audit = journal.inspect(self.path, out.footer)["input_coverage"]
        self.assertEqual(audit["consistent_unique"], 4)
        self.assertEqual(audit["zero_trades"], 1)
        self.assertEqual(audit["first_record_before_cutoff"], 1)
        self.assertEqual(audit["first_record_in_interval"], 2)
        self.assertEqual(audit["first_record_after_or_at_entry"], 1)
        self.assertFalse(audit["timeliness_verified"])

    def test_truncation_and_corruption(self):
        footer = self.make([self.one])
        body = self.path.read_bytes()
        self.path.write_bytes(body.splitlines(keepends=True)[0])
        with self.assertRaises(ValueError):
            journal.inspect(self.path)
        self.path.write_bytes(body.replace(b"skip", b"watch", 1))
        with self.assertRaises(ValueError):
            journal.inspect(self.path, footer)
        self.path.write_bytes(body + b"{}\n")
        with self.assertRaises(ValueError):
            journal.inspect(self.path)

    def test_duplicate_conflicts_are_quarantined(self):
        other = {**self.one, "prefix_sha256": "0" * 64}
        h = self.make([self.one, other, self.one])
        summary = journal.inspect(self.path, h)
        self.assertEqual(summary["unique_outcomes"], {"conflict": 1})
        self.assertEqual(summary["amounts"], {})
        self.assertEqual(summary["input_coverage"]["consistent_unique"], 0)

    def test_incomplete_is_reported(self):
        with self.assertRaises(KeyboardInterrupt), journal.Journal(self.path) as out:
            out.add(journal.message(self.one))
            raise KeyboardInterrupt
        with self.assertRaises(ValueError):
            journal.inspect(self.path)


@unittest.skipUnless(RAW, "pytoniq-core is needed only for raw files")
class Inputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = api.load()
        cls.first = DEMO.read_bytes().splitlines(keepends=True)[0]

    def test_unchanged_raw_answers(self):
        report = self.model.check()
        self.assertTrue(report["raw_pages_replayed"])
        self.assertEqual(report["conflicts_suppressed"], 1)

    def test_invalid_then_good(self):
        text = b'{"id":"a","id":"b"}' + b"\n" + b"f" * 20000 + b"\n\n" + self.first
        out = list(self.model.stream(BytesIO(text), ROOT))
        self.assertEqual([r["line"] for r in out], [1, 2, 4])
        self.assertEqual(
            [r["status"] for r in out], ["invalid", "invalid", "consistent"]
        )
        self.assertTrue(
            all(item["profiles"] is None and "v2" not in item for item in out[:2])
        )
        self.assertTrue(out[-1]["matched_expected_sha256"])

    def test_per_read_integrity(self):
        job = json.loads(self.first)
        job["readings"][1]["sha256"][1] = "1" * 64
        res = list(self.model.stream(BytesIO(encode(job) + self.first), ROOT))
        self.assertEqual(res[0]["status"], "invalid")
        self.assertEqual(res[1]["status"], "consistent")

    def test_reject_relative_escape(self):
        job = json.loads(self.first)
        job["readings"][0]["prefix"] = "../forbidden.bin"
        res = next(self.model.stream(BytesIO(encode(job)), ROOT))
        self.assertEqual(res["status"], "invalid")
        self.assertNotIn("forbidden", res["error"])

    def test_duplicate_jobs_and_mismatch(self):
        group = release.rt.example_pairs()
        with self.assertRaises(api.Reject):
            self.model([group[0][0], group[1][1]])
        with self.assertRaises(api.Reject):
            self.model([group[0][0]] * 4)

    def test_one_decode_for_exact_duplicate_but_every_sha_checked(self):
        pair = release.rt.example_pairs()[0][0]
        engine = self.model._predict._adapter[0]
        with patch.object(engine, "_decode", wraps=engine._decode) as dec:
            reply = self.model([pair, pair[:2], pair])
            self.assertEqual(dec.call_count, 1)
            self.assertEqual(reply["observations"], 3)
            self.assertEqual(reply["distinct_file_pairs"], 1)
            self.assertFalse(reply["matched_expected_sha256"])
            self.model([pair, pair])
            self.assertEqual(dec.call_count, 2)
            bad = (pair[0], pair[1], ("0" * 64, pair[2][1]))
            with self.assertRaises(api.Reject):
                self.model([pair, bad])
            self.assertEqual(dec.call_count, 3)

    def test_repeated_reader_does_not_reuse_changed_bytes(self):
        factory, prefix, pins = release.rt.example_pairs()[0][0]
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "prefix.bin"
            wire = prefix.read_bytes()
            if wire.startswith(b"\x1f\x8b"):
                p.write_bytes(wire + b" ")
                with self.assertRaises(api.Reject):
                    self.model([(factory, prefix), (factory, p)])
                wire = gzip.decompress(wire)
            p.write_bytes(wire + b" ")
            valid = self.model([(factory, prefix), (factory, p)])
            self.assertEqual(valid["status"], "consistent")
            self.assertEqual(valid["distinct_file_pairs"], 2)
            p.write_bytes(b"not a page")
            with self.assertRaises(api.Reject):
                self.model([(factory, prefix, pins), (factory, p)])

    def test_empty_pages(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "empty"
            path.write_bytes(encode({"transactions": []}))
            with self.assertRaises(api.Reject):
                self.model.one(path, path)

    def test_no_network_for_inference(self):
        with patch(
            "socket.socket.connect", side_effect=AssertionError("unexpected I/O")
        ):
            row = self.model(release.rt.example_pairs()[0])
            self.assertEqual(row["network_requests"], 0)
            self.assertFalse(row["delivery_verified"])

    def test_portable_unseen_sample(self):
        report = replay.verify("later", SAMPLE_PINS["later"])
        self.assertEqual(report["launches"], 99)
        self.assertEqual(report["profiles"], 396)
        self.assertAlmostEqual(
            report["brier"], evidence.card()["audit"]["later"]["metrics"]["brier"]
        )

    def test_no_future_capture(self):
        import time

        with TemporaryDirectory() as td:
            out = Path(td) / "unavailable"
            t = int(time.time())
            with self.assertRaises(ValueError):
                snapshot.collect(out, t, t + 60, None)
            self.assertFalse(out.exists())

    def test_postfreeze_unseen_issuers(self):
        r = replay.verify("after_freeze", SAMPLE_PINS["after_freeze"])
        self.assertEqual(r["zero_trades"], r["post_freeze"])
        self.assertEqual(
            (r["launches"], r["profiles"], r["positive_tokens"], r["watch_last_pass"]),
            (4, 16, 0, 0),
        )
        truth = evidence.card()["audit"]["after_freeze"]
        self.assertAlmostEqual(r["mse"], truth["metrics"]["mse"])
        self.assertAlmostEqual(r["brier"], truth["metrics"]["brier"])
        self.assertEqual(truth["counts"]["stress20_profiles"], 4)

    def test_graded_log(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "cohort.jsonl"
            report = replay.verify("prior", SAMPLE_PINS["prior"], log_path=log)
            receipt = report["receipt"]
            verified = replay.against(log, receipt, "prior", SAMPLE_PINS["prior"])
            self.assertTrue(verified["receipt_checked"])
            self.assertAlmostEqual(
                report["brier"], verified["matched_evaluation"]["brier"]
            )
            self.assertAlmostEqual(report["mse"], verified["matched_evaluation"]["mse"])
            with self.assertRaises(ValueError):
                replay.against(log, receipt, "later", SAMPLE_PINS["later"])
            with self.assertRaises(ValueError):
                replay.against(log, "0" * 64, "prior", SAMPLE_PINS["prior"])
            with self.assertRaises(FileExistsError):
                replay.verify("prior", SAMPLE_PINS["prior"], log_path=log)
            rows = list(journal.read_journal(log, receipt))

            def reject(name, changed):
                path = Path(tmp) / name
                with journal.Journal(path) as out:
                    for row in changed:
                        out.add(row)
                with self.assertRaises(ValueError):
                    replay.against(path, out.footer, "prior", SAMPLE_PINS["prior"])

            reject("omit", rows[1:])
            reject("order", reversed(rows))
            reject("extra", rows + rows[-1:])
            forged = deepcopy(rows)
            forged[0]["v2"]["policy"]["state"] = "watch"
            forged[0]["v2"]["policy"]["stake_nanoton"] = 123
            reject("policy", forged)
            forged = deepcopy(rows)
            forged[-1]["files_sha256_list"][0]["factory"] = "f" * 64
            reject("page", forged)

    def test_capture_with_offline_transport(self):
        folder = release.BASE / "runtime/samples/later"
        factory = (folder / "001-factory.bin").read_bytes()
        prefix = (folder / "001-prefix.bin").read_bytes()
        rows = json.loads(prefix)["transactions"]
        first = encode({"transactions": rows[:1]})
        ts = json.loads(factory)["transactions"][0]["now"]
        with TemporaryDirectory() as td:
            out = Path(td) / "demo"
            q = []
            inputs = iter([factory, first, prefix])

            def getter(params):
                q.append(params)
                return next(inputs)

            doc = snapshot.collect(out, ts, ts + 60, getter)
            self.assertEqual(doc["launches"], 1)
            self.assertFalse(doc["scored"])
            self.assertEqual(q[-1]["end_utime"] - q[-1]["start_utime"], 14)
            self.assertEqual(q[1]["limit"], 1)
            wire = (out / "jobs.jsonl").read_bytes()
            self.assertEqual(doc["jobs_sha256"], sha256(wire).hexdigest())
            self.assertEqual(
                next(self.model.stream(BytesIO(wire), out))["status"], "observed"
            )
            with self.assertRaises(ValueError):
                snapshot.collect(out, ts, ts + 60, getter)

    def test_failed_capture_leaves_no_half_job(self):
        folder = release.BASE / "runtime/samples/later"
        factory = (folder / "001-factory.bin").read_bytes()
        ts = json.loads(factory)["transactions"][0]["now"]
        inputs = iter([factory, encode({"transactions": []})])
        with TemporaryDirectory() as td:
            out = Path(td) / "failed"
            with self.assertRaises(ValueError):
                snapshot.collect(out, ts, ts + 60, lambda q: next(inputs))
            self.assertFalse(out.exists())
            self.assertEqual(list(Path(td).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
