"""Validate raw bytes, account identity and the time boundary of each request."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256

from model.engine.baseline import payouts as release
from model.engine.pricing import execution as market

from .types import Age


@dataclass(slots=True)
class ForecastRequest:
    """Keep checks local to one invocation even if the engine masks exceptions."""

    master_bytes: bytes = field(repr=False)
    age: Age
    cutoff_utc: int
    token: str | None = field(repr=False)
    failure_reason: str = "invalid_evidence"

    def require(self, ok: bool, code: str) -> None:
        if not ok:
            self.failure_reason = code
            raise ValueError(code)


class PageAdapter:
    """Validate in-memory Factory and token pages through the file reader contract.

    Reuse the release's page, chain, genesis, time and curve checks verbatim.
    Bytes are immutable, so the file descriptor checks do not apply.
    """

    def __init__(self, engine):
        self._engine = engine
        self._decode = engine._decode

    def _read_pair(self, factory, request: ForecastRequest, expected, first):
        prefix = request.master_bytes
        local = self._engine.local
        pattern = self._engine.pattern
        feed = first.probe.feed
        blobs = (factory, prefix)
        local._need(
            all(
                type(page) is bytes and 0 < len(page) <= first.probe.MAX_BODY
                for page in blobs
            ),
            "Raw page size/type",
        )
        page_hashes = tuple(sha256(page).hexdigest() for page in blobs)
        request.require(
            expected is None or expected == page_hashes, "page_checksum_mismatch"
        )
        factory_rows = local._page(factory, feed.idx, feed.FACTORY)
        master_rows = local._page(prefix, feed.idx)
        deployment = feed.factory_candidates(factory_rows).get(
            master_rows[0]["account"]
        )
        local._need(deployment is not None, "Factory launch")
        activation_utc = master_rows[0]["now"]
        request.require(
            request.cutoff_utc == activation_utc + request.age, "cutoff_mismatch"
        )
        if request.token is not None:
            request.require(
                type(request.token) is str
                and market.token(master_rows[0]["account"]) == request.token,
                "token_mismatch",
            )
        earliest_release_ns = pattern.ISSUED_NS
        if request.age == 15:
            earliest_release_ns = max(
                earliest_release_ns, release.core.resilient.ISSUED_NS
            )
        request.require(
            activation_utc * 10**9 >= earliest_release_ns, "before_base_release"
        )
        local._window(
            deployment[0]["factory_tx"]["chain_utc"], activation_utc, pattern.ISSUED_NS
        )
        return (
            deployment,
            master_rows,
            {
                "source": "memory",
                "files_sha256": {"factory": page_hashes[0], "prefix": page_hashes[1]},
                "matched_expected_sha256": expected is not None,
                **dict.fromkeys(pattern.CHECKS, False),
            },
        )


def adapt_pages(adapter):
    engine, first = adapter
    return PageAdapter(engine), first
