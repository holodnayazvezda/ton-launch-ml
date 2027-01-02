"""The single decision path for decoded pages and the bundled example."""

from __future__ import annotations

from dataclasses import replace

from model.engine.common.artifacts import require
from model.engine.early.predictor import Predictor as Reference
from model.engine.exit import features, risk
from model.engine.exit.predictor import Predictor as Exit
from model.engine.late.probabilities import SIZES as REPORT_SIZES
from model.engine.opening.predictor import CLOCK
from model.engine.opening.predictor import Predictor as Opening
from model.engine.policy.selection import CUTOFF
from model.engine.pricing.execution import SIZES

from . import pages, response
from .types import CLOCKS, Forecast


class DecisionModel:
    """Run either an explicit stage or both in sequence, stopping on the first offer."""

    def __init__(self):
        self.opening = Opening()
        self.reference = Reference(preload=False)
        self.exit = Exit()
        require(CUTOFF == self.opening.asof == self.exit.asof, "Mixed training cutoffs")
        require(
            CLOCKS[1] == CLOCK and CLOCKS[15][2] == self.exit.times[self.exit.slot],
            "Clock mismatch",
        )
        require(tuple(SIZES) == REPORT_SIZES, "Incompatible stake grids")

    def evaluate(self, view, age: int | None) -> Forecast:
        launch = view["prefix"]["launch"]
        if launch["activation_utc"] < CUTOFF:
            return response.unavailable(age or 1, "before_weights")
        if age == 15:
            return self._exit(view)
        prediction = self.opening.predict(pages.first_second(view))
        first = response.opening_forecast(launch, prediction, CUTOFF)
        if age == 1 or first.policy_state != "skip":
            return first
        return replace(self._exit(view), opening=first)

    def _exit(self, view):
        activation = view["prefix"]["launch"]["activation_utc"]
        if activation * 10**9 < pages.BASE_RELEASE_NS:
            return response.unavailable(15, "before_base_release")
        row = self.reference.score_view(view)
        base, eligible = features.reference(row)
        if row["cash15"] is None or not eligible.any():
            return response.unavailable(15, "no_eligible_stake")
        decision = self.exit.predict(
            features.project(self.reference, view),
            base,
            eligible,
            activation,
            risk.read_cash(row),
        )
        return response.exit_forecast(row, decision, CUTOFF)
