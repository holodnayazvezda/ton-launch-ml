"""Expose a research forecast after two matching, consecutive master reads.

Use one guard per token and observation age with one serial local API Session.
Request numbers, times, offsets, query limits and pins come from acquisition.
Matching requests may share the same raw bytes. Agreement does not establish
independence, completeness, actual delivery time or permission to trade.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import zlib
from dataclasses import dataclass, field
from itertools import pairwise

import ton_ml_indexed as idx
import ton_ml_latency as feed
from ton_v3_plus.local_api import Forecast, Session

__all__ = ("Decision", "Page", "Pages", "Receipt", "RepeatGuard")

BUDGET_NS = 40_000_000
NS = 1_000_000_000
PIN = re.compile("[a-f0-9]{64}")


@dataclass(frozen=True, slots=True)
class Page:
    """A pinned response to one query offset, before reassembly."""

    offset: int
    body: bytes = field(repr=False)
    sha256: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Pages:
    """Include the original query limit and ascending or descending LT order.

    The first offset is zero. Only the terminal page may be shorter than
    limit. If the last nonempty response was full, supply a final empty page.
    """

    parts: tuple[Page, ...] = field(repr=False)
    limit: int = idx.LIMIT
    order: str = "asc"

    @classmethod
    def single(
        cls, body: bytes, sha256: str, *, limit: int = idx.LIMIT, order: str = "asc"
    ) -> Pages:
        """One response. Supply limit when the actual query used a smaller cap."""
        return cls((Page(0, body, sha256),), limit, order)


@dataclass(frozen=True, slots=True)
class Receipt:
    """Master query, from first request to last page, in Unix UTC nanoseconds."""

    number: int
    asked_ns: int
    received_ns: int


@dataclass(frozen=True, slots=True)
class Decision:
    """Only 'agreed' exposes a Forecast. Duration is for this call alone."""

    status: str
    elapsed_ns: int
    forecast: Forecast | None = field(default=None, repr=False)
    input_completeness_verified: bool = field(default=False, init=False)
    delivery_verified: bool = field(default=False, init=False)
    execution_allowed: bool = field(default=False, init=False)
    trading_signal: bool = field(default=False, init=False)


class _Reject(Exception):
    pass


def _need(condition, reason="invalid_evidence"):
    if not condition:
        raise _Reject(reason)


def _pin(x):
    return type(x) is str and PIN.fullmatch(x) is not None


def _decode(raw, ceiling=idx.MAX_BODY):
    # Match the checked decoder's top-level grammar and reject trailing gzip
    # streams and duplicate fields, including when reassembling pagination.
    if raw.startswith(b"\x1f\x8b"):
        z = zlib.decompressobj(31)
        raw = z.decompress(raw, ceiling + 1)
        _need(
            z.eof and not z.unused_data and not z.unconsumed_tail, "invalid_compression"
        )
    _need(0 < len(raw) <= ceiling, "body_limit")

    def finite(x):
        val = float(x)
        _need(math.isfinite(val))
        return val

    doc = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=idx.unique,
        parse_constant=finite,
        parse_float=finite,
    )
    _need(
        type(doc) is dict
        and doc.keys() <= {"transactions", "metadata", "address_book"}
        and all(type(doc.get(k, {})) is dict for k in ("metadata", "address_book"))
    )
    rows = doc["transactions"]
    _need(type(rows) is list)
    return rows, len(raw)


def _canonical(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("ascii")


def _body(bundle):
    _need(
        type(bundle) is Pages
        and type(bundle.parts) is tuple
        and 0 < len(bundle.parts) <= idx.LIMIT
        and type(bundle.limit) is int
        and 1 <= bundle.limit <= idx.LIMIT
        and type(bundle.order) is str
        and bundle.order in ("asc", "desc"),
        "invalid_pagination",
    )
    items = bundle.parts
    width = bundle.limit
    single = width == idx.LIMIT and len(items) == 1
    total = decoded = 0
    merged = []
    for i, part in enumerate(items):
        _need(
            type(part) is Page
            and type(part.offset) is int
            and part.offset == i * width,
            "invalid_offset",
        )
        _need(type(part.body) is bytes and part.body, "invalid_evidence")
        total += len(part.body)
        _need(total <= feed.MAX_BODY, "body_limit")
        _need(_pin(part.sha256), "invalid_page_pins")
        if single:
            # Hand the exact bytes and caller's pin to Session.forecast.
            return part.body, part.sha256, None
        _need(
            hashlib.sha256(part.body).hexdigest() == part.sha256,
            "page_checksum_mismatch",
        )
        txs, n = _decode(part.body, idx.MAX_BODY - decoded)
        decoded += n
        terminal = i == len(items) - 1
        _need(
            (len(txs) < width if terminal else len(txs) == width), "unclosed_pagination"
        )
        _need(len(merged) + len(txs) < idx.LIMIT, "row_limit")
        merged.extend(txs)
    _need(merged, "invalid_evidence")
    lt = [idx.number(x["lt"]) for x in merged]
    _need(
        all(a < b if bundle.order == "asc" else a > b for a, b in pairwise(lt)),
        "page_order",
    )
    # Full predecessor links, state hashes and activation are verified by
    # Session on the joined chain. No deduplication and no out-of-range trim.
    blob = _canonical({"transactions": merged})
    _need(len(blob) <= feed.MAX_BODY, "body_limit")
    return blob, hashlib.sha256(blob).hexdigest(), merged


def _evidence(factory, master, cached_factory):
    """Return two private commitments. A stable Factory pin can be reused."""
    mr = master[2] if master[2] is not None else _decode(master[0])[0]
    if cached_factory is None:
        fr = factory[2] if factory[2] is not None else _decode(factory[0])[0]
        account = mr[0]["account"]
        selected = [
            tx
            for tx in fr
            if any(
                msg.get("destination") == account and idx.opcode(msg) == idx.INIT_MEME
                for msg in tx["out_msgs"]
            )
        ]
        _need(len(selected) == 1, "factory_identity")
        cached_factory = hashlib.sha256(_canonical(selected[0])).digest()
    txs = sorted(mr, key=lambda tx: idx.number(tx["lt"]))
    # Include every field of the matched deployment and every master tx.
    # In particular this covers failed attempts and events with no fills.
    return cached_factory, hashlib.sha256(_canonical(txs)).digest()


class RepeatGuard:
    """Compare adjacent, non-overlapping master queries for one fixed token.

    A changed observation is eligible to confirm the following one. A broken,
    missing, rejected or late observation interrupts the chain. Call discard()
    explicitly if acquisition failed before observe() could be invoked.
    """

    def __init__(
        self,
        session: Session,
        *,
        age: int,
        covered_until_utc_exclusive: int,
        expected_token_sha256: str,
    ):
        if not (
            type(age) is int
            and age in (15, 80)
            and type(covered_until_utc_exclusive) is int
            and covered_until_utc_exclusive > age
            and _pin(expected_token_sha256)
        ):
            raise ValueError("Invalid token or observation interval")
        self._session = session
        self._age = age
        self._until = covered_until_utc_exclusive
        self._token = expected_token_sha256
        self._n = 0
        self._last = 0
        self.discard()

    def discard(self) -> None:
        """Break adjacency without allowing receipt numbers to be reused."""
        self._previous = None
        self._pins = None

    def _receipt(self, r):
        _need(
            type(r) is Receipt
            and all(type(x) is int for x in (r.number, r.asked_ns, r.received_ns))
            and r.number > self._n
            and self._last <= r.asked_ns < r.received_ns <= time.time_ns(),
            "invalid_receipt",
        )
        self._n = r.number
        self._last = r.received_ns
        _need(r.asked_ns >= self._until * NS, "too_early")
        _need(r.received_ns < (self._until + 5) * NS, "too_late")

    def observe(self, receipt: Receipt, factory: Pages, master: Pages) -> Decision:
        """Validate one receipt against the pinned token, cutoff and public API.

        For archive replay the time estimate adds only this call's duration
        to the reported receive time. A live client must also check its actual
        delivery clock, queueing delay and the expiry of any displayed result.
        """
        start = time.perf_counter_ns()
        response = None
        candidate = pins = None
        try:
            self._receipt(receipt)
            f, m = _body(factory), _body(master)
            pins = (f[1], m[1])
            try:
                row = self._session.forecast(
                    f[0],
                    m[0],
                    age=self._age,
                    covered_until_utc_exclusive=self._until,
                    expected_pages=pins,
                    expected_token_sha256=self._token,
                )
            except Exception:  # noqa: BLE001 - conceal private model state
                raise _Reject("model_error") from None
            _need(isinstance(row, Forecast), "model_error")
            _need(row.available, row.reason or "invalid_evidence")
            _need(
                row.input_completeness_verified is False
                and row.execution_allowed is False
                and row.trading_signal is False
                and row.research_only is True
                and row.token_sha256 == self._token
                and row.activation_utc + self._age == self._until
                and row.clock[0] == self._age
            )
            # Even a repeated raw hash must be checked by the public API.
            # Only skip a second canonicalization when both bytes are identical.
            if pins == self._pins:
                candidate = self._previous
            else:
                same_factory = self._pins is not None and pins[0] == self._pins[0]
                candidate = _evidence(f, m, self._previous[0] if same_factory else None)
            if self._previous is None:
                status = "pending"
            elif self._previous != candidate:
                status = "changed"
            else:
                status = "agreed"
                response = row
        except _Reject as err:
            status = str(err)
            candidate = pins = None
        except Exception:  # noqa: BLE001 - fail closed on malformed external input
            # Never include untrusted payloads in diagnostics.
            status = "invalid_evidence"
            candidate = pins = None
        self._previous, self._pins = candidate, pins
        elapsed = time.perf_counter_ns() - start
        if elapsed > BUDGET_NS:
            self.discard()
            return Decision("local_timeout", elapsed)
        if (
            candidate is not None
            and receipt.received_ns + elapsed >= (self._until + 5) * NS
        ):
            self.discard()
            return Decision("too_late", elapsed)
        return Decision(status, elapsed, response)
