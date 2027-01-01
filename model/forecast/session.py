"""Load both inference engines once for one serial caller."""

from __future__ import annotations

import re
from time import perf_counter_ns

from model.engine.early import predictor as early_predictor
from model.engine.late import calibration as payoff_view
from model.engine.late import eligibility as second
from model.engine.late import predictor as late_predictor
from model.engine.late.probabilities import SIZES
from model.engine.pricing import execution as market

from .pages import ForecastRequest, adapt_pages
from .response import early_forecast, late_forecast, unavailable
from .types import CLOCKS, Age, Forecast


class Session:
    """Load both pinned engines once. A call emits four diagnostics, never orders."""

    def __init__(self) -> None:
        if tuple(market.SIZES) != SIZES:
            raise RuntimeError("Incompatible stake grids")
        self._early = early_predictor.Session()
        self._late = late_predictor.Session(payoff_view.load())
        self._early._model._adapter = adapt_pages(self._early._model._adapter)
        self._late.adapter = adapt_pages(self._late.adapter)

    def forecast(
        self,
        factory: bytes,
        master: bytes,
        *,
        age: Age,
        covered_until_utc_exclusive: int,
        expected_pages: tuple[str, str] | None = None,
        expected_token_sha256: str | None = None,
    ) -> Forecast:
        """Score one finalized prefix [activation, activation+age) from raw JSON or gzip.

        The caller supplies the observation cut from acquisition, never the last
        transaction time. SHA-256 pins refer to raw bytes in Factory, master order.
        """
        started_ns = perf_counter_ns()
        if type(age) is not int or age not in CLOCKS:
            raise ValueError("age must be 15 or 80")
        if type(covered_until_utc_exclusive) is not int:
            return unavailable(age, "invalid_cutoff")
        if expected_pages is not None and (
            type(expected_pages) is not tuple
            or len(expected_pages) != 2
            or not all(
                type(checksum) is str and re.fullmatch("[0-9a-f]{64}", checksum)
                for checksum in expected_pages
            )
        ):
            return unavailable(age, "invalid_page_pins")
        request = ForecastRequest(
            master, age, covered_until_utc_exclusive, expected_token_sha256
        )
        engine = self._early if age == 15 else self._late
        try:
            row = engine.one(factory, request, expected_pages)
        except ValueError:
            return unavailable(age, request.failure_reason)
        if row["over_budget"]:
            return unavailable(age, "local_timeout")
        section = row["cash15"] if age == 15 else row
        if (
            row["execution_allowed"] is not False
            or row["trading_signal"] is not False
            or (section and tuple(section["clock"]) != CLOCKS[age])
        ):
            raise RuntimeError("Incompatible offline release")
        result = early_forecast(row) if age == 15 else late_forecast(row)
        if perf_counter_ns() - started_ns > second.LIMIT:
            return unavailable(age, "local_timeout")
        return result
