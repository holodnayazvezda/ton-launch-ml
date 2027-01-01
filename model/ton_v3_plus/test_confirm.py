"""Integrity, order, fail-closed and workload checks against sealed, non-live data."""

from __future__ import annotations

import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from . import confirm as c
from . import confirm_demo as trial
from . import confirm_examples as s


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = s.fixtures()
        cls.model = c.Session()

    def setUp(self):
        self.v = self.fixture[8]
        self.f = self.v.factory
        self.m = self.v.master
        self.rows = s.decode(self.m.parts[0].body)["transactions"]
        self.g = s.new(self.model, self.v)

    def send(self, n, status="pending", *, g=None, f=None, p=None, stamp=None):
        g = self.g if g is None else g
        reply = g.observe(
            s.stamp(self.v, n) if stamp is None else stamp,
            self.f if f is None else f,
            self.m if p is None else p,
        )
        self.assertEqual(reply.status, status)
        self.assertEqual(reply.forecast is not None, status == "agreed")
        self.assertFalse(
            reply.input_completeness_verified
            or reply.trading_signal
            or reply.execution_allowed
        )
        if reply.forecast:
            self.assertFalse(reply.forecast.input_completeness_verified)
        return reply

    def test_trial(self):
        result = trial.replay(self.model)
        self.assertEqual(result["distinct_master_raw_encodings"], 1)
        self.assertEqual(result["numeric_comparisons"], 16)
        self.assertLess(result["max_absolute_difference"], 1e-12)

    def test_actual_late_indexing(self):
        for i, k in enumerate(("pending", "changed", "agreed"), 1):
            v = self.fixture[6 + i]
            self.send(i, k, f=v.factory, p=v.master)

    def test_actual_80(self):
        for i in (4, 10):
            g = s.new(self.model, self.fixture[i], 80)
            for n in range(1, 4):
                v = self.fixture[i + n - 1]
                q = self.send(
                    n,
                    "pending" if n == 1 else "agreed",
                    g=g,
                    f=v.factory,
                    p=v.master,
                    stamp=s.stamp(v, n, age=80),
                )
                if n > 1:
                    self.assertIsNotNone(q.forecast.demand)
                    self.assertIsNone(q.forecast.policy_state)

    def test_adjacent_only(self):
        a, bv = self.fixture[7], self.fixture[8]
        for n, (x, status) in enumerate(
            (
                (a, "pending"),
                (bv, "changed"),
                (a, "changed"),
                (bv, "changed"),
                (bv, "agreed"),
            ),
            1,
        ):
            self.send(n, status, p=x.master)

    def test_same_frame_rejected(self):
        self.send(1)
        self.send(1, "invalid_receipt")
        self.send(2)
        self.send(3, "agreed")
        self.g.discard()
        self.send(4)

    def test_overlap_or_reverse(self):
        self.send(1)
        self.send(2, "invalid_receipt", stamp=replace(s.stamp(self.v, 1), number=2))
        self.send(
            3, "invalid_receipt", stamp=replace(s.stamp(self.v, 3), received_ns=0)
        )
        self.send(4, "invalid_receipt", stamp=replace(s.stamp(self.v, 4), number=True))
        self.send(
            5,
            "invalid_receipt",
            stamp=replace(s.stamp(self.v, 5), received_ns=time.time_ns() + 10**11),
        )
        self.send(6)
        self.send(7, "agreed")

    def test_cut_boundaries(self):
        epoch = (self.v.t0 + 15) * c.NS
        self.send(1, "too_early", stamp=c.Receipt(1, epoch - 2, epoch - 1))
        self.send(2, stamp=c.Receipt(2, epoch, epoch + 1))
        self.send(3, "too_late", stamp=c.Receipt(3, epoch + 4 * c.NS, epoch + 5 * c.NS))

    def test_declared_remaining_time_exhausted(self):
        self.send(1)
        end = (self.v.t0 + 20) * c.NS
        self.send(2, "too_late", stamp=c.Receipt(2, end - 2, end - 1))

    def test_formal_timeout_clears_previous(self):
        self.send(1)
        clock = iter((0, c.BUDGET_NS + 1))
        with patch.object(
            c,
            "time",
            SimpleNamespace(time_ns=time.time_ns, perf_counter_ns=lambda: next(clock)),
        ):
            self.send(2, "local_timeout")
        self.send(3)
        self.send(4, "agreed")

    def test_equal_packaging_not_required(self):
        self.send(1)
        rows = self.rows[::-1]
        z = self.send(
            2,
            "agreed",
            p=s.single(s.pack(rows, compressed=True, decorate=True)),
            f=s.single(
                s.pack(s.decode(self.f.parts[0].body)["transactions"], decorate=True)
            ),
        )
        self.assertIn("agreed", repr(z))
        self.assertNotIn(self.v.token, repr(z))
        self.assertNotIn(self.m.parts[0].sha256, repr(self.m))

    def test_all_fields_count(self):
        # Even with identical lt/hash, a transaction payload difference is not agreement.
        self.send(1)
        changed = list(self.rows)
        changed[-1] = dict(changed[-1], extra_check=1)
        self.send(2, "changed", p=s.single(s.pack(changed)))
        self.send(3, "changed")
        self.send(4, "agreed")

    def test_factory_payload_counts(self):
        self.send(1)
        changed = s.decode(self.f.parts[0].body)["transactions"]
        target = self.rows[0]["account"]
        for tx in changed:
            if any(m.get("destination") == target for m in tx["out_msgs"]):
                tx["extra_check"] = "different"
        self.send(2, "changed", f=s.single(s.pack(changed)))

    def test_late_row_is_not_trimmed(self):
        self.send(1)
        bad = list(self.rows)
        bad[-1] = dict(bad[-1], now=self.v.t0 + 15)
        self.send(2, "invalid_evidence", p=s.single(s.pack(bad)))
        self.send(3)
        self.send(4, "agreed")

    def test_wrong_actor_or_cutoff(self):
        a = self.fixture[4]
        self.send(
            1, "token_mismatch", g=s.new(self.model, replace(self.v, token=a.token))
        )
        self.send(
            2, "cutoff_mismatch", g=s.new(self.model, replace(self.v, t0=self.v.t0 - 1))
        )
        self.send(3, "invalid_evidence", f=a.factory)

    def test_duplicate_key_compression_and_pin(self):
        self.send(1)
        bad = b'{"transactions":[],"transactions":[]}'
        self.send(2, "invalid_evidence", p=s.single(bad))
        self.send(
            3,
            "page_checksum_mismatch",
            p=c.Pages.single(self.m.parts[0].body, "a" * 64),
        )
        self.send(4, "invalid_page_pins", p=c.Pages.single(bad, "abc"))
        self.send(5, "invalid_evidence", p=s.single(self.m.parts[0].body * 2))
        self.send(6)
        self.send(7, "agreed")

    def test_paginated_both_orders_and_end(self):
        self.send(1)
        for n, w in enumerate((1, 2, 3, 4), 2):
            a = s.split(self.m.parts[0].body, limit=w, desc=n % 2 == 0)
            f = s.split(self.f.parts[0].body, limit=1, desc=n % 2 == 1)
            self.send(n, "agreed", p=a, f=f)
            self.assertLess(len(s.decode(a.parts[-1].body)["transactions"]), w)

    def test_truncated_page_limit_and_offset(self):
        z = s.split(self.m.parts[0].body, 1)
        self.send(1)
        self.send(2, "unclosed_pagination", p=replace(z, parts=z.parts[:-1]))
        self.send(3, "invalid_offset", p=replace(z, parts=(z.parts[0], *z.parts[2:])))
        self.send(4, "unclosed_pagination", p=replace(z, limit=2))
        self.send(5, "invalid_pagination", p=replace(z, limit=True))
        self.send(6)
        self.send(7, "agreed")

    def test_duplicate_and_gapped_predecessor(self):
        z = s.split(self.m.parts[0].body, 1)
        rows = z.parts
        dup = replace(z, parts=(rows[0], replace(rows[0], offset=1), *rows[2:]))
        self.send(1, "page_order", p=dup)
        broken = replace(
            z, parts=(rows[0], replace(rows[2], offset=1), replace(rows[3], offset=2))
        )
        self.send(2, "invalid_evidence", p=broken)
        self.send(3, "page_order", p=replace(z, order="desc"))
        self.send(
            4,
            "page_checksum_mismatch",
            p=replace(z, parts=(replace(rows[0], sha256="0" * 64), *rows[1:])),
        )

    def test_paginated_malformed(self):
        a = s.split(self.m.parts[0].body, 1)

        def first(x):
            return replace(a, parts=(s.page(x), *a.parts[1:]))

        self.send(1, "invalid_evidence", p=first(b'{"transactions":[],"test":1}'))
        self.send(
            2, "invalid_evidence", p=first(b'{"transactions":[],"transactions":[]}')
        )
        self.send(3, "invalid_compression", p=first(a.parts[0].body * 2))
        self.send(4, "invalid_evidence", p=first(b'{"transactions":[],"metadata":[]}'))
        self.send(
            5,
            "invalid_evidence",
            p=first(b'{"transactions":[],"metadata":{"invalid":NaN}}'),
        )

    def test_global_caps(self):
        many = s.page(s.pack([{"lt": str(n)} for n in range(c.idx.LIMIT)]))
        end = s.page(s.pack([]), offset=c.idx.LIMIT)
        self.send(1, "row_limit", p=c.Pages((many, end)))
        self.send(2, "body_limit", p=s.single(b"x" * (c.feed.MAX_BODY + 1)))
        self.send(3, "invalid_pagination", p=c.Pages((many,), limit=c.idx.LIMIT + 1))

    def test_explicit_smaller_single_page_limit(self):
        body = s.pack(self.rows)
        p = s.page(body)
        self.send(
            1,
            "unclosed_pagination",
            p=c.Pages.single(body, p.sha256, limit=len(self.rows)),
        )
        self.send(2, p=c.Pages.single(body, p.sha256, limit=len(self.rows) + 1))
        self.send(3, "agreed")

    def test_missing_read_restarts_comparison(self):
        self.send(1)
        self.g.discard()
        self.send(2)
        self.send(3, "agreed")

    def test_invalid_engine_is_not_a_positive(self):
        self.send(1)
        with patch.object(self.model, "forecast", side_effect=RuntimeError("private")):
            answer = self.send(2, "model_error")
            self.assertNotIn("private", repr(answer))
        self.send(3)
        self.send(4, "agreed")

    def test_first_call_timeout_does_not_seed_second(self):
        clock = iter((0, c.BUDGET_NS + 1))
        with patch.object(
            c,
            "time",
            SimpleNamespace(time_ns=time.time_ns, perf_counter_ns=lambda: next(clock)),
        ):
            self.send(1, "local_timeout")
        self.send(2)
        self.send(3, "agreed")

    def test_constructor_boundaries(self):
        for age in (True, 15.0, 20, 245):
            with self.assertRaises(ValueError):
                s.new(self.model, self.v, age)
        with self.assertRaises(ValueError):
            s.new(self.model, replace(self.v, token="bad"))

    def test_no_proof_for_two_identical_omissions(self):
        early = self.fixture[7]
        self.send(1, f=early.factory, p=early.master)
        y = self.send(2, "agreed", f=early.factory, p=early.master)
        self.assertFalse(y.forecast.input_completeness_verified)


if __name__ == "__main__":
    unittest.main()
