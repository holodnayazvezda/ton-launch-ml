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
from .types import Age, Forecast, observation_age

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "example.json"


def forecast_example(age: Age | None = None) -> Forecast:
    """The example contains inputs only. No weights or stored predictions in the JSON."""
    observation_age(age)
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
