"""Offline checks using only the packaged examples and sealed trial01.

A local synthetic time origin is used in the test for the archived case.
The runtime exposes no test clock and accepts no caller-supplied timestamps
as the system time. The frozen Session and RepeatGuard are not patched.
"""

from __future__ import annotations

import hashlib
import json
import unittest
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter_ns
from unittest.mock import patch

from ton_v2 import release
from ton_v3_plus import confirm as c
from ton_v3_plus import confirm_demo, confirm_examples, recording

from . import factory_fast as ff
from .startup import start

T0 = 1798630998
NS = 10**9


@contextmanager
def _at(utc_ns, mono_ns=None):
    """Shift the adapter clock origins only. Elapsed time still runs normally."""
    origin = perf_counter_ns()
    reference = utc_ns if mono_ns is None else mono_ns
    with (
        patch.object(ff, "time_ns", lambda: utc_ns + perf_counter_ns() - origin),
        patch.object(
            ff, "perf_counter_ns", lambda: reference + perf_counter_ns() - origin
        ),
    ):
        yield


class PortableFactory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.timings = start()
        f, p, cls.pins = release.rt.example_pairs()[1][0]
        cls.raw = f.read_bytes()
        cls.master = p.read_bytes()
        cls.source = c.Pages.single(cls.raw, cls.pins[0])
        cls.page = c.Pages.single(cls.master, cls.pins[1])
        cls.query = ff.FactoryRequest(T0 - 90, T0 + 1, T0 * NS + 1, T0 * NS + 2)
        cls.reference = {
            age: cls.model.forecast(
                cls.raw,
                cls.master,
                age=age,
                covered_until_utc_exclusive=T0 + age,
                expected_pages=cls.pins,
            )
            for age in (15, 80)
        }
        cls.token = cls.reference[15].token_sha256
        if not all(
            x.available and x.token_sha256 == cls.token for x in cls.reference.values()
        ):
            raise RuntimeError("Preflight failed")

    @classmethod
    def tearDownClass(cls):
        del cls.model

    def test_receipt_must_be_timely(self):
        batch = ff.Factory(self.query, self.source)
        with self.assertRaisesRegex(ff.Rejected, "late_factory"):
            batch.bind(self.model, activation_utc=T0, expected_token_sha256=self.token)

    def test_bad_origin(self):
        with self.assertRaises(ff.Rejected):
            ff.Factory(self.query, c.Pages.single(self.raw, "0" * 64))

    def test_non_target_is_checked(self):
        rows = c._decode(self.raw)[0]
        self.assertEqual(len(rows), 2)
        rows[0]["finality"] = "unconfirmed"
        raw = c._canonical({"transactions": rows})
        page = c.Pages.single(raw, hashlib.sha256(raw).hexdigest())
        with self.assertRaises(ff.Rejected):
            ff.Factory(self.query, page)

    def test_storage_and_pair(self):
        with _at((T0 + 1) * NS):
            handle = ff.Factory(self.query, self.source).bind(
                self.model, activation_utc=T0, expected_token_sha256=self.token
            )
        self.assertTrue(ff.verify_origin(handle.proof, self.source))
        self.assertFalse(
            ff.verify_origin(replace(handle.proof, source_pins=()), self.source)
        )
        for age in (15, 80):
            for i in (1, 2):
                stamp = (T0 + age) * NS + i * 200_000_000
                with _at(stamp):
                    event = handle.observe(
                        age, c.Receipt(i, stamp - 1_000_000, stamp), self.page
                    )
                self.assertFalse(event.execution_allowed or event.delivery_verified)
                if i == 1:
                    self.assertEqual(event.status, "pending")
                    self.assertIsNone(event.forecast)
                else:
                    self.assertEqual(event.status, "agreed")
                    self.assertEqual(event.forecast, self.reference[age])

    def test_once_per_token_no_revalidation(self):
        with _at((T0 + 1) * NS), patch.object(ff, "_read", wraps=ff._read) as parse:
            page = ff.Factory(self.query, self.source)
            self.assertEqual(len(page.tokens), 2)
            prior = page.processing_ns
            first = page.bind(
                self.model, activation_utc=T0, expected_token_sha256=self.token
            )
            self.assertGreater(page.processing_ns, prior)
            # Duplicate bindings must not issue fresh independent guards.
            for _ in range(2):
                with self.assertRaisesRegex(ff.Rejected, "already_bound"):
                    page.bind(
                        self.model, activation_utc=T0, expected_token_sha256=self.token
                    )
            other = next(k for k in page.tokens if k != self.token)
            # This second deployment is 58 s older. A hypothetical later
            # activation passes the initial bounds but must fail on this master.
            unrelated = page.bind(
                self.model, activation_utc=T0, expected_token_sha256=other
            )
            self.assertEqual(parse.call_count, 1)
            self.assertNotEqual(
                first.proof.compact_sha256, unrelated.proof.compact_sha256
            )
            self.assertLessEqual(
                first.proof.processing_ns, unrelated.proof.processing_ns
            )
            self.assertLessEqual(unrelated.proof.processing_ns, page.processing_ns)
            self.assertLessEqual(page.processing_ns, c.BUDGET_NS)
        for i in (1, 2):
            stamp = (T0 + 15) * NS + i * 200_000_000
            rr = c.Receipt(i, stamp - 1_000_000, stamp)
            with _at(stamp):
                bad = unrelated.observe(15, rr, self.page)
                good = first.observe(15, rr, self.page)
            self.assertIsNone(bad.forecast)
            self.assertNotIn(bad.status, ("pending", "agreed"))
            self.assertEqual(good.status, "pending" if i == 1 else "agreed")
        self.assertEqual(good.forecast, self.reference[15])

    def test_paginated_factory_and_terminal_page(self):
        with _at((T0 + 1) * NS):
            source = confirm_examples.split(self.raw, limit=1, desc=True)
            self.assertEqual(len(source.parts), 3)
            batch = ff.Factory(self.query, source)
            handle = batch.bind(
                self.model, activation_utc=T0, expected_token_sha256=self.token
            )
            self.assertTrue(ff.verify_origin(handle.proof, source))
            with self.assertRaises(ff.Rejected):
                ff.Factory(self.query, replace(source, parts=source.parts[:-1]))

    def test_cutoff_before_15_for_both_ages(self):
        with _at((T0 + 1) * NS):
            batch = ff.Factory(self.query, self.source)
        with _at((T0 + 15) * NS), self.assertRaisesRegex(ff.Rejected, "late_factory"):
            batch.bind(self.model, activation_utc=T0, expected_token_sha256=self.token)

    def test_changed_master_not_confirmed(self):
        v = confirm_examples.fixtures()
        token = v[7].token
        t0 = v[7].t0
        query = ff.FactoryRequest(t0 - 90, t0 + 1, t0 * NS + 1, t0 * NS + 2)
        with _at((t0 + 1) * NS):
            handle = ff.Factory(query, v[7].factory).bind(
                self.model, activation_utc=t0, expected_token_sha256=token
            )
        for i, status in enumerate(("pending", "changed", "agreed"), 1):
            example = v[i + 6]
            self.assertEqual(example.factory, v[7].factory)
            rr = confirm_examples.stamp(example, i)
            with _at(rr.received_ns):
                event = handle.observe(15, rr, example.master)
            self.assertEqual(event.status, status)
            self.assertEqual(event.forecast is not None, i == 3)

    def test_archived_first_acquisition(self):
        # fixtures verifies the signed-off summary, ledger, raw and score pins.
        samples = list(confirm_demo.fixtures())
        self.assertEqual(len(samples), 3)
        ledger = {
            row["n"]: row
            for row in map(
                json.loads,
                (recording.TRIAL / "requests.jsonl").read_bytes().splitlines(),
            )
        }
        opening, activated = ledger[97], ledger[98]
        self.assertEqual(opening["job"]["kind"], "factory")
        self.assertEqual(activated["job"]["kind"], "activation")
        meta = opening["meta"]
        self.assertEqual(meta["status"], 200)
        source = c.Pages.single(
            (recording.TRIAL / "pages" / "000097.bin").read_bytes(),
            opening["sha"],
            limit=meta["limit"],
        )
        query = ff.FactoryRequest(
            meta["query_from"],
            meta["query_to_exclusive"],
            opening["asked"]["utc_ns"],
            opening["received"]["utc_ns"],
        )
        with _at(**opening["received"]):
            batch = ff.Factory(query, source)
        # Bind exclusively from discovery and activation prior to first score.
        token = ff.market.token(activated["job"]["account"])
        t0 = activated["parsed"]["activation"]
        with _at(**activated["received"]):
            handle = batch.bind(
                self.model, activation_utc=t0, expected_token_sha256=token
            )
        self.assertTrue(ff.verify_origin(handle.proof, source))
        self.assertLess(handle.proof.bound_ns, (t0 + 15) * NS)
        comparisons = 0
        for n, (old, offset, confirmed, rr, f, m) in enumerate(samples, 101):
            self.assertEqual(rr.number, n)
            self.assertEqual((old["t0"], old["token_sha256"]), (t0, token))
            self.assertEqual(f, source)
            self.assertEqual(offset, (15, 17, 19)[n - 101])
            self.assertEqual(confirmed, n == 102)
            with _at(**ledger[n]["received"]):
                decision = handle.observe(15, rr, m)
            self.assertFalse(
                decision.delivery_verified
                or decision.execution_allowed
                or decision.input_completeness_verified
            )
            self.assertEqual(decision.status, "pending" if n == 101 else "agreed")
            if n == 101:
                self.assertIsNone(decision.forecast)
                continue
            result = decision.forecast
            expected = old["v3_plus"]
            self.assertEqual(
                (result.policy_state, result.policy_reason),
                (expected["policy"]["state"], expected["policy"]["reason"]),
            )
            for profile in result.profiles:
                saved = expected["by_nanoton"][str(profile.stake_nanoton)]
                self.assertAlmostEqual(
                    profile.p_positive, saved["p_stressed_positive"], delta=1e-12
                )
                self.assertAlmostEqual(
                    profile.p_loss20, saved["p_stressed_loss20"], delta=1e-12
                )
                comparisons += 2
        self.assertEqual(comparisons, 16)


if __name__ == "__main__":
    unittest.main()
