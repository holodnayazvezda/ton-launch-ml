"""One serial, preloaded session for historical replay or successive live snapshots."""

from __future__ import annotations

import gc
from dataclasses import dataclass, replace
from threading import Lock
from time import perf_counter_ns
from weakref import WeakSet

from model.engine.baseline import scoring
from model.engine.chain.verification import Reject
from model.engine.late import calibration, eligibility, predictor

from . import pages, response
from .decision import DecisionModel
from .types import CLOCKS, Age, Forecast, observation_age


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Pending:
    """A single-use continuation issued after a skip in this session."""

    opening: Forecast
    fingerprint: str


class Session:
    """Load weights and the transaction decoder before starting any request timer."""

    def __init__(self) -> None:
        self._decoder, self._chain = pages.adapt_pages(scoring.adapter())
        self._model = DecisionModel()
        self._diagnostic = predictor.Session(calibration.load())
        self._diagnostic.adapter = self._decoder, self._chain
        self._pending: WeakSet[Pending] = WeakSet()
        self._lock = Lock()
        gc.collect()

    def forecast(
        self,
        factory: bytes,
        master: bytes,
        *,
        covered_until_utc_exclusive: int,
        age: Age | None = None,
        expected_pages: tuple[str, str] | None = None,
        expected_token_sha256: str | None = None,
    ) -> Forecast:
        """Replay the two stages on a closed 15 s window or inspect one explicit age."""
        request = pages.ForecastRequest(
            master, age, covered_until_utc_exclusive, expected_token_sha256
        )
        result, _ = self._run(factory, request, expected_pages)
        return result

    def begin(
        self,
        factory: bytes,
        master: bytes,
        *,
        covered_until_utc_exclusive: int,
        expected_pages: tuple[str, str] | None = None,
        expected_token_sha256: str | None = None,
    ) -> tuple[Forecast, Pending | None]:
        """Only the closed first second is valid here. Keep the handle only for a skip."""
        request = pages.ForecastRequest(
            master, 1, covered_until_utc_exclusive, expected_token_sha256
        )
        return self._run(factory, request, expected_pages, begin=True)

    def finish(
        self,
        pending: Pending,
        factory: bytes,
        master: bytes,
        *,
        covered_until_utc_exclusive: int,
        expected_pages: tuple[str, str] | None = None,
    ) -> Forecast:
        """Consume the handle and compare the same launch at age 15. Never offer twice."""
        if type(pending) is not Pending:
            return response.unavailable(15, "no_pending_launch")
        request = pages.ForecastRequest(master, 15, covered_until_utc_exclusive, None)
        result, _ = self._run(factory, request, expected_pages, pending=pending)
        return result

    def _run(
        self,
        factory: bytes,
        request: pages.ForecastRequest,
        pins: tuple[str, str] | None,
        *,
        begin: bool = False,
        pending: Pending | None = None,
    ) -> tuple[Forecast, Pending | None]:
        started = perf_counter_ns()
        age = observation_age(request.age)
        if not self._lock.acquire(blocking=False):
            return response.unavailable(age, "session_busy"), None
        try:
            if pending is not None:
                if pending not in self._pending:
                    return response.unavailable(15, "no_pending_launch"), None
                self._pending.remove(pending)
                request.token = pending.opening.token_sha256
                if request.cutoff_utc != pending.opening.activation_utc + 15:
                    return response.unavailable(15, "cutoff_mismatch"), None

            continuation = None
            if age == 80:
                result = self._report(factory, request, pins)
            else:
                view = self._decoder.view(factory, request, pins, self._chain)
                if pending is not None and pages.identity(view) != pending.fingerprint:
                    return response.unavailable(15, "changed_first_second"), None
                result = self._model.evaluate(view, request.age)
                if pending is not None:
                    result = replace(result, opening=pending.opening)
                if begin and result.available and result.policy_state == "skip":
                    continuation = Pending(result, pages.identity(view))

            if perf_counter_ns() - started > eligibility.LIMIT:
                return response.unavailable(age, "local_timeout"), None
            if continuation is not None:
                self._pending.add(continuation)
            return result, continuation
        except Reject:
            return response.unavailable(age, request.failure_reason), None
        finally:
            self._lock.release()

    def _report(self, factory, request, pins):
        """The optional +80 demand report never opens or changes positions."""
        try:
            row = self._diagnostic.one(factory, request, pins)
        except ValueError:
            return response.unavailable(80, request.failure_reason)
        if row["over_budget"]:
            return response.unavailable(80, "local_timeout")
        if (
            row["execution_allowed"] is not False
            or row["trading_signal"] is not False
            or tuple(row["clock"]) != CLOCKS[80]
        ):
            raise RuntimeError("Incompatible offline report")
        return response.late_forecast(row)
