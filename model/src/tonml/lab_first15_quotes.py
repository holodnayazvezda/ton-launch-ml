from __future__ import annotations

from . import lab_early_quotes as q
from .core import TON, require

STAKES = q.AMOUNTS
KEYS = q.AMOUNT_KEYS
AGE = 15


def project(launch, events):
    """Validated events only. Never accept a longer sequence as a +15 prefix."""
    t0 = launch["activation_utc"]
    require(
        all(t0 <= e["event_utc"] < t0 + AGE for e in events),
        "Observation escaped the +15 boundary",
    )
    x, _, offered = q.features.e.inputs(launch, events, AGE, "relative")
    state = q.ENGINE.state({"launch": launch, "events": events})
    fee = state["parameters"]["base_fee_bps"]
    require(
        state["graduated_60s"] == x["graduated_60s"] and fee == x["base_fee_bps"],
        "Different +15 states",
    )
    shared = q.features.strict.domain.vector(x, q.MARKET_COLUMNS)
    group = 0 if x["buyers"] == 0 else 1 if x["buyers"] < 5 else 2
    cells = {str(stake): q._quote(state, stake, fee, shared, group) for stake in STAKES}
    require(
        (cells[str(TON)] is not None) == offered, "Wrong canonical quote eligibility"
    )
    return cells
