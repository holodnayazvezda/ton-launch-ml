"""Validate once on arrival. Bind a Factory deployment before activation +15s.

Uses the frozen V3 Plus code in a trusted, serial process. Do not deserialize
internal objects or accept a projection from another process. Keep the original
source pages, acquisition receipts and immutable pins for independent replay.
No networking, persistence, clock overrides or trading capabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from time import perf_counter_ns, time_ns
from types import MappingProxyType

import ton_ml_latency as feed
from ton_v2 import market
from ton_v3_plus import confirm as c
from ton_v3_plus.local_api import Session

from . import factory_cells

__all__ = ("Factory", "FactoryRequest", "Proof", "Rejected", "verify_origin")

_NS = 1_000_000_000
_DRIFT_NS = 100_000_000


@dataclass(frozen=True, slots=True)
class FactoryRequest:
    """One completed Factory query, first send through final receipt, UTC."""

    start_utc: int
    end_utc_exclusive: int
    asked_ns: int
    received_ns: int


@dataclass(frozen=True, slots=True)
class Proof:
    """Reproducible binding, not a signature, input or proof of delivery."""

    request: FactoryRequest
    limit: int
    order: str
    source_pins: tuple[str, ...] = field(repr=False)
    token_sha256: str = field(repr=False)
    compact_sha256: str = field(repr=False)
    factory_utc: int
    activation_utc: int
    factory_checked_ns: int
    bound_ns: int
    processing_ns: int


class Rejected(ValueError):
    """Fixed diagnostic codes only. Do not bypass these by filtering the input."""


def _need(ok, code="invalid_factory"):
    if not ok:
        raise Rejected(code)


def _clock():
    return time_ns(), perf_counter_ns()


def _span(reference, point):
    wall, mono = point
    logical = reference[0] + mono - reference[1]
    _need(
        wall >= reference[0]
        and mono >= reference[1]
        and abs(logical - wall) <= _DRIFT_NS,
        "clock_drift",
    )
    return min(wall, logical), max(wall, logical)


def _query(q):
    _need(
        type(q) is FactoryRequest
        and all(
            type(i) is int
            for i in (q.start_utc, q.end_utc_exclusive, q.asked_ns, q.received_ns)
        )
        and 0 < q.start_utc < q.end_utc_exclusive <= 2**32
        # Same maximum as archive ton_ml_window.Query. An acquisition
        # service must still apply its own, possibly shorter, request limits.
        and q.end_utc_exclusive - q.start_utc <= 86_400
        and q.end_utc_exclusive <= q.asked_ns // _NS + 1
        and 0 < q.asked_ns < q.received_ns,
        "invalid_factory_receipt",
    )


def _read(q, pages):
    """No externally decoded rows. Validate all launches, even unrelated ones."""
    try:
        # Validates real offset/limit/order, all page hashes in pagination and
        # combined limits. The single-page fast path defers its pin to us.
        raw, expected, _ = c._body(pages)
        _need(sha256(raw).hexdigest() == expected, "page_checksum_mismatch")
        rows, candidates = factory_cells.decode(raw, q.start_utc, q.end_utc_exclusive)
        _need(
            q.start_utc <= rows[0]["now"] and rows[-1]["now"] < q.end_utc_exclusive,
            "factory_out_of_range",
        )
        _need(candidates, "missing_deployment")
        # decode enforces distinct normalized tx hashes, intact predecessor
        # and account-state chains, finality, account, BOCs and envelopes.
        indexed = {feed.idx.hexhash(r["hash"]): r for r in rows}
        table = {}
        for address, (deployment, _) in candidates.items():
            token = market.token(address)
            _need(token not in table, "ambiguous_token")
            tx = indexed[deployment["factory_tx"]["hash"]]
            compact = c._canonical({"transactions": [tx]})
            _need(len(compact) <= feed.MAX_BODY, "body_limit")
            table[token] = (
                tx["now"],
                c.Pages.single(compact, sha256(compact).hexdigest()),
            )
        return MappingProxyType(table), tuple(p.sha256 for p in pages.parts)
    except Rejected:
        raise
    except c._Reject as err:
        raise Rejected(str(err)) from None
    except Exception:  # noqa: BLE001 - malformed upstream data must remain private
        raise Rejected("invalid_factory") from None


def _bounds(t0, f, q):
    _need(type(t0) is int and f <= t0 < f + 60, "invalid_activation")
    _need(q.end_utc_exclusive <= t0 + 15, "late_factory")


def verify_origin(proof: Proof, source: c.Pages) -> bool:
    """Recompute the original-to-derived relation offline. Never returns a score.

    Caller must authenticate its own journal. Matching bytes cannot establish
    the truth of acquisition metadata, wall-clock times or missing events.
    """
    try:
        _need(type(proof) is Proof and c._pin(proof.token_sha256))
        q = proof.request
        _query(q)
        table, pins = _read(q, source)
        f, compact = table[proof.token_sha256]
        t0 = proof.activation_utc
        _bounds(t0, f, q)
        return bool(
            type(proof.limit) is int
            and source.limit == proof.limit
            and type(proof.order) is str
            and source.order == proof.order
            and type(proof.source_pins) is tuple
            and pins == proof.source_pins
            and c._pin(proof.compact_sha256)
            and compact.parts[0].sha256 == proof.compact_sha256
            and type(proof.factory_utc) is int
            and f == proof.factory_utc
            and all(
                type(i) is int
                for i in (proof.factory_checked_ns, proof.bound_ns, proof.processing_ns)
            )
            and q.received_ns
            <= proof.factory_checked_ns
            <= proof.bound_ns
            < (t0 + 15) * _NS
            and t0 * _NS <= proof.bound_ns
            and 0 <= proof.processing_ns <= c.BUDGET_NS
        )
    except Exception:  # noqa: BLE001 - no raw input in verification errors
        return False


class Factory:
    """Prevalidate one complete response in memory, before master scoring.

    No master data required. Every candidate is safe to look up by token hash
    but is usable only after bind() checks its deadline against activation.
    No untrusted decoded objects or serialized prepared artifacts are accepted.
    """

    __slots__ = (
        "_checked",
        "_issued",
        "_limit",
        "_order",
        "_pins",
        "_query",
        "_spent",
        "_start",
        "_table",
    )

    def __init__(self, request: FactoryRequest, source: c.Pages):
        self._start = _clock()
        _query(request)
        _need(request.received_ns <= self._start[0], "invalid_factory_receipt")
        self._query = request
        self._issued = set()
        self._table, self._pins = _read(request, source)
        self._limit = source.limit
        self._order = source.order
        done = _clock()
        self._checked = _span(self._start, done)[1]
        self._spent = done[1] - self._start[1]
        _need(self._spent <= c.BUDGET_NS, "local_timeout")

    @property
    def tokens(self):
        return tuple(self._table)

    @property
    def processing_ns(self):
        """Cumulative work for this original page, including earlier bind attempts."""
        return self._spent

    def bind(
        self, session: Session, *, activation_utc: int, expected_token_sha256: str
    ):
        """Bind both ages before +15 using independently supplied activation metadata.

        The trusted local API still independently checks the activation time,
        target, issuance, StateInit and original deployment-to-master message.
        One binding per token in this batch. The caller owns cross-batch
        deduplication. Never reset history by constructing a second handle.
        """
        start = _clock()
        _need(self._spent <= c.BUDGET_NS, "local_timeout")
        try:
            binding = self._bind(session, activation_utc, expected_token_sha256, start)
        finally:
            # Charge work, including failed attempts, but not the wait between
            # distinct incoming activation messages. A timeout exhausts the page.
            self._spent += max(0, perf_counter_ns() - start[1])
        _need(self._spent <= c.BUDGET_NS, "local_timeout")
        return binding

    def _bind(self, session, t0, key, start):
        _need(type(session) is Session, "invalid_session")
        _need(c._pin(key) and key in self._table, "token_mismatch")
        _need(key not in self._issued, "already_bound")
        f, compact = self._table[key]
        _bounds(t0, f, self._query)
        first, last = _span(self._start, start)
        _need(first >= t0 * _NS, "before_activation")
        _need(
            last < (t0 + 15) * _NS and self._checked < (t0 + 15) * _NS, "late_factory"
        )
        binding = _Bound(session, self._start, compact, key, t0)
        end = _clock()
        bound = _span(self._start, end)[1]
        cost = self._spent + end[1] - start[1]
        _need(0 <= cost <= c.BUDGET_NS, "local_timeout")
        _need(self._checked <= bound < (t0 + 15) * _NS, "late_factory")
        binding._proof = Proof(
            self._query,
            self._limit,
            self._order,
            self._pins,
            key,
            compact.parts[0].sha256,
            f,
            t0,
            self._checked,
            bound,
            cost,
        )
        self._issued.add(key)
        done = _clock()
        _need(0 <= self._spent + done[1] - start[1] <= c.BUDGET_NS, "local_timeout")
        _need(_span(self._start, done)[1] < (t0 + 15) * _NS, "late_factory")
        return binding


class _Bound:
    """Two independent, private RepeatGuards, both locked to the same deployment."""

    __slots__ = ("_g", "_proof", "_source", "_start")

    def __init__(self, session, anchor, source, pin, t0):
        self._source = source
        self._start = anchor
        self._g = {
            age: c.RepeatGuard(
                session,
                age=age,
                covered_until_utc_exclusive=t0 + age,
                expected_token_sha256=pin,
            )
            for age in (15, 80)
        }

    @property
    def proof(self):
        return self._proof

    def discard(self, age):
        """Call on any failed acquisition before feeding the next receipt."""
        _need(type(age) is int and age in self._g, "invalid_age")
        self._g[age].discard()

    def observe(self, age: int, receipt: c.Receipt, master: c.Pages) -> c.Decision:
        """One current master read; no old or expired live results are exposed."""
        start = _clock()
        if type(age) is not int or age not in self._g:
            for g in self._g.values():
                g.discard()
            return c.Decision("invalid_age", perf_counter_ns() - start[1])
        guard = self._g[age]
        cutoff = (self._proof.activation_utc + age) * _NS
        expiry = cutoff + 5 * _NS
        result = None
        try:
            earliest, latest = _span(self._start, start)
            _need(earliest >= cutoff, "too_early")
            _need(latest < expiry, "too_late")
            _need(
                type(receipt) is c.Receipt
                and type(receipt.received_ns) is int
                and receipt.received_ns <= start[0],
                "invalid_receipt",
            )
            event = guard.observe(receipt, self._source, master)
            status = event.status
            elapsed = _clock()
            after = _span(self._start, elapsed)[1]
            _need(
                after < expiry and receipt.received_ns + elapsed[1] - start[1] < expiry,
                "too_late",
            )
            result = event.forecast
        except Rejected as err:
            status = str(err)
            guard.discard()
        except Exception:  # noqa: BLE001 - do not let an uncertain read confirm
            status = "invalid_evidence"
            guard.discard()
        duration = perf_counter_ns() - start[1]
        if duration > c.BUDGET_NS:
            guard.discard()
            return c.Decision("local_timeout", duration)
        return c.Decision(status, duration, result)
