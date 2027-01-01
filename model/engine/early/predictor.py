from __future__ import annotations

import gc

from model.engine.baseline import payouts as release
from model.engine.baseline import timing as journal
from model.engine.early import constraints as support_view
from model.engine.early import depth as anchor_view
from model.engine.early import ensemble as portable
from model.engine.early import exit_scenarios as bounded_view
from model.engine.early import payouts as cash_data


def extend(bundle, row, target):
    panel = row["v3_plus"]
    if not panel["by_nanoton"]:
        return None
    data = {}
    for k, item in panel["by_nanoton"].items():
        if item is None:
            data[k] = None
        else:
            p = [row["profiles"][k]["events"][e] for e in release.core.EVENTS]
            data[k] = [p, item["p_stressed_loss20"], item["p_stressed_positive"]]
    return cash_data.predict(
        bundle, row["t0"], panel["diagnostics"]["fee_bps"], data, target
    )


class Predictor(portable.Predictor):
    def __init__(self, *, preload=True, target=2000):
        super().__init__(preload=preload)
        self.payout = cash_data.load()
        self.support = support_view.precompute(self.payout)
        self.depth = anchor_view.load()
        self.bounded_ns = bounded_view.load()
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
            support_view.attach(self.payout, self.support, row, views[0]["prefix"])
            anchor_view.attach(self.depth, row, views[0]["prefix"])
            bounded_view.attach(self.depth, self.bounded_ns, row)
        return row

    def _closed(self, record):
        item = super()._closed(record)
        item["cash15"] = None
        return item


class Session(portable.Session):
    def __init__(self, target=2000):
        self._model = Predictor(target=target)
        gc.collect()

    def __call__(self, readings):
        row = portable.timeout(journal.timed(self._model, readings))
        if row["over_budget"]:
            row["cash15"] = None
        return row
