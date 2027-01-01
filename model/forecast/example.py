"""Run normalized inputs through the deployed predictors without a chain decoder."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from model.engine.common import manifest
from model.engine.common.artifacts import require
from model.engine.late import arrivals, calibration, demand, predictor

from .decision import DecisionModel
from .response import late_forecast
from .types import CLOCKS, Age, Forecast

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "example.json"


def forecast_example(age: Age | None = None) -> Forecast:
    """The example contains inputs only. No weights or stored predictions in the JSON."""
    if age is not None and (type(age) is not int or age not in CLOCKS):
        raise ValueError("age must be 1, 15 or 80")
    raw = EXAMPLE_PATH.read_bytes()
    require(
        sha256(raw).hexdigest() == manifest.EXAMPLE, "The bundled example was modified"
    )
    inputs = json.loads(raw)
    if age != 80:
        return DecisionModel().evaluate(inputs["first"], age)
    prefix = inputs["second"]
    return late_forecast(
        predictor.evaluate(
            calibration.load(),
            demand.params(),
            arrivals.load(),
            predictor.load(),
            prefix["launch"],
            prefix["events"],
        )
    )
