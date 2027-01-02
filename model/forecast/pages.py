"""Decode a closed TON window and bind both observations to the same deployment."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from hashlib import sha256

from model.engine.baseline import scoring
from model.engine.chain import page_contract, verification
from model.engine.common.artifacts import encode
from model.engine.pricing import execution

from .types import Age, observation_age

BASE_RELEASE_NS = max(page_contract.ISSUED_NS, scoring.resilient.ISSUED_NS)


@dataclass(slots=True)
class ForecastRequest:
    master_bytes: bytes = field(repr=False)
    age: Age | None
    cutoff_utc: int
    token: str | None = field(repr=False)
    failure_reason: str = "invalid_evidence"

    def require(self, ok: bool, code: str) -> None:
        if not ok:
            self.failure_reason = code
            raise ValueError(code)

    def verify_pages(
        self, factory: bytes, expected: tuple[str, str] | None, limit: int
    ) -> tuple[str, str]:
        blobs = (factory, self.master_bytes)
        self.require(type(self.cutoff_utc) is int, "invalid_cutoff")
        self.require(
            all(type(page) is bytes and 0 < len(page) <= limit for page in blobs),
            "invalid_pages",
        )
        if expected is not None:
            self.require(
                type(expected) is tuple
                and len(expected) == 2
                and all(
                    type(s) is str and re.fullmatch("[0-9a-f]{64}", s) for s in expected
                ),
                "invalid_page_pins",
            )
        page_hashes = (sha256(factory).hexdigest(), sha256(self.master_bytes).hexdigest())
        self.require(
            expected is None or expected == page_hashes, "page_checksum_mismatch"
        )
        return page_hashes

    def verify_window(self, activation: int, creation: int, latest: int) -> None:
        age = observation_age(self.age)
        self.require(self.cutoff_utc == activation + age, "cutoff_mismatch")
        self.require(self.cutoff_utc * 10**9 <= time.time_ns(), "invalid_cutoff")
        self.require(latest < self.cutoff_utc, "late_transaction")
        self.require(creation <= activation < creation + 60, "factory_window")
        # A combined request checks the reference release only if it actually reaches +15.
        if self.age in (15, 80):
            release = BASE_RELEASE_NS if self.age == 15 else page_contract.ISSUED_NS
            self.require(activation * 10**9 >= release, "before_base_release")


def first_second(view):
    """Filter before computing any features, including failed and unfilled orders."""
    prefix = view["prefix"]
    start = prefix["launch"]["activation_utc"]
    return {
        "prefix": {
            "launch": prefix["launch"],
            "events": [e for e in prefix["events"] if e["event_utc"] == start],
        },
        "records": [tx for tx in view["records"] if tx["utime"] == start],
        "flags": [view["flags"][0]],
    }


def identity(view) -> str:
    """Compare the normalized first second even if the API batches the pages differently."""
    return sha256(encode([view["factory_tx"], first_second(view)])).hexdigest()


class PageAdapter:
    """One reader for activation, the reference model and the separate +80 report."""

    def __init__(self, engine):
        self._decode = engine._decode

    def _read_pair(self, factory, request: ForecastRequest, expected, first):
        feed = first.probe.feed
        page_hashes = request.verify_pages(factory, expected, first.probe.MAX_BODY)
        factory_rows = verification._page(factory, feed.idx, feed.FACTORY)
        rows = verification._page(request.master_bytes, feed.idx)
        account, activation = rows[0]["account"], rows[0]["now"]
        deployment = feed.factory_candidates(factory_rows).get(account)
        request.require(deployment is not None, "missing_factory")
        if request.token is not None:
            request.require(
                type(request.token) is str
                and execution.token(account) == request.token,
                "token_mismatch",
            )
        request.verify_window(
            activation,
            deployment[0]["factory_tx"]["chain_utc"],
            max(rows[-1]["now"], factory_rows[-1]["now"]),
        )
        return (
            deployment,
            rows,
            {
                "source": "memory",
                "files_sha256": {"factory": page_hashes[0], "prefix": page_hashes[1]},
                "matched_expected_sha256": expected is not None,
                **dict.fromkeys(page_contract.CHECKS, False),
            },
        )

    def view(self, factory, request, expected, first):
        """Decode message bodies, chain links, orders and curve state exactly once."""
        try:
            pair, rows, source = self._read_pair(factory, request, expected, first)
            decoded, records, flags = self._decode(pair, rows, first)
            request.require(
                decoded["t0"] == rows[0]["now"]
                and decoded["ordered_transactions"]
                == [[tx["lt"], tx["hash"]] for tx in records],
                "invalid_evidence",
            )
            return dict(
                prefix=decoded["prefix"],
                records=records,
                flags=list(flags),
                factory_tx=pair[0]["factory_tx"],
                **source,
            )
        except Exception:
            # Nested TON parsers may raise many exceptions containing raw address data.
            raise verification.Reject(request.failure_reason) from None


def adapt_pages(adapter):
    engine, first = adapter
    return PageAdapter(engine), first
