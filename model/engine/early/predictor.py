"""Attach payout estimates to the +15 s reference forecast."""

from __future__ import annotations

from model.engine.baseline import payouts as release
from model.engine.early import constraints, depth, ensemble, exit_scenarios, payouts


def extend(bundle, row, target):
    panel = row["v3_plus"]
    if not panel["by_nanoton"]:
        return None
    data = {}
    for stake, item in panel["by_nanoton"].items():
        if item is None:
            data[stake] = None
        else:
            events = row["profiles"][stake]["events"]
            probabilities = [events[name] for name in release.core.EVENTS]
            data[stake] = [
                probabilities,
                item["p_stressed_loss20"],
                item["p_stressed_positive"],
            ]
    return payouts.predict(
        bundle, row["t0"], panel["diagnostics"]["fee_bps"], data, target
    )


class Predictor(ensemble.Predictor):
    def __init__(self, *, preload=True, target=2000):
        super().__init__(preload=preload)
        self.payout = payouts.load()
        self.support = constraints.precompute(self.payout)
        self.depth = depth.load()
        self.bounded_ns = exit_scenarios.load()
        self.target = target

    def score_view(self, view):
        """Use a decoded, validated prefix for the +80 reference distribution."""
        score = self._checked(view)
        if score["profiles"] is None:
            record = release.core.combine(
                [score], release.predictor.MODEL, source="local_view"
            )
            row = self._closed(record)
        else:
            row = self._finish([score], [view], "local_view")
        if row["execution_allowed"] is not False or row["trading_signal"] is not False:
            raise RuntimeError("Unexpected execution permissions")
        return row

    def _finish(self, rows, views, source):
        row = super()._finish(rows, views, source)
        row["cash15"] = extend(self.payout, row, self.target)
        if row["cash15"]:
            constraints.attach(self.payout, self.support, row, views[0]["prefix"])
            depth.attach(self.depth, row, views[0]["prefix"])
            exit_scenarios.attach(self.depth, self.bounded_ns, row)
        return row

    def _closed(self, record):
        item = super()._closed(record)
        item["cash15"] = None
        return item
