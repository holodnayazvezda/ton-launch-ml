"""Optional startup check against the pinned, quiet tutorial deployment 04."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

from ton_v2 import release
from ton_v3_plus.local_api import Session


@dataclass(frozen=True, slots=True)
class Startup:
    load_ns: int
    fixture_ns: int
    age15_ns: int
    age80_ns: int


def start() -> tuple[Session, Startup]:
    """One resident session, both ages warmed. Raises on any failed preflight.

    Run once before subscribing. No live input, downloads, scoring output or
    forced changes to timeouts. Relative to the standard packaged examples.
    """
    t = perf_counter_ns()
    model = Session()
    load = perf_counter_ns() - t
    t = perf_counter_ns()
    f, p, pins = release.rt.example_pairs()[1][0]
    factory, master = f.read_bytes(), p.read_bytes()
    fixture = perf_counter_ns() - t
    times = []
    key = None
    for age in (15, 80):
        t = perf_counter_ns()
        item = model.forecast(
            factory,
            master,
            age=age,
            covered_until_utc_exclusive=1798630998 + age,
            expected_pages=pins,
            expected_token_sha256=key,
        )
        elapsed = perf_counter_ns() - t
        if not (
            item.available
            and item.research_only
            and not item.execution_allowed
            and not item.trading_signal
            and item.activation_utc == 1798630998
            and item.token_sha256
            and elapsed <= 40_000_000
        ):
            raise RuntimeError("Startup fixture rejected")
        times.append(elapsed)
        key = item.token_sha256
    return model, Startup(load, fixture, *times)
