"""Run the packaged launch through the same prediction and response code."""

from __future__ import annotations

import json
from pathlib import Path

from model.engine.baseline import scoring
from model.engine.early import predictor as early_predictor
from model.engine.late import arrivals as arrivals_view
from model.engine.late import calibration as payoff_view
from model.engine.late import demand as demand_view
from model.engine.late import predictor as late_predictor

from .response import early_forecast, late_forecast
from .types import CLOCKS, Age, Forecast

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "example.json"


def forecast_example(age: Age = 15) -> Forecast:
    """Score only the chosen prefix. The example contains no precomputed answers."""
    if type(age) is not int or age not in CLOCKS:
        raise ValueError("age must be 15 or 80")
    inputs = json.loads(EXAMPLE_PATH.read_bytes())
    if age == 15:
        view = inputs["first"]
        engine = early_predictor.Predictor(preload=False)
        score = scoring._score(engine._model, view)
        row = engine._finish([score], [view], "archived_example")
        return early_forecast(row)

    prefix = inputs["second"]
    row = late_predictor.evaluate(
        payoff_view.load(),
        demand_view.params(),
        arrivals_view.load(),
        late_predictor.load(),
        prefix["launch"],
        prefix["events"],
    )
    return late_forecast(row)
