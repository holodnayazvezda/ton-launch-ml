"""Read the same feature layouts as the two fitted exit forests."""

from __future__ import annotations

import numpy as np

from model.engine.common.artifacts import require
from model.engine.early.ensemble import COLUMNS
from model.engine.features import order_flow, orders, peers, wallets
from model.engine.pricing import execution


def project(reader, view):
    """Use only the frozen context of the reference model and a closed 15 s window."""
    prefix = view["prefix"]
    parties = wallets.parties(prefix)
    require(prefix["through_utc_exclusive"] == parties[0] + 15, "Exit input window")
    marks = orders.from_view(view)
    common = execution.common(prefix, reader._roles)
    base = order_flow.vector(common, prefix, marks, "intent")
    context = peers.features(reader._peer_state, peers.groups(prefix), parties[0])
    # Neither fitted projection uses the burst block.
    repeats = wallets.repeat_features(reader.memory["state"], parties)
    wallet = wallets.wallet_features(reader.memory["book"], parties)
    return {
        name: np.asarray(
            wallets.vector(name, base, context, (), repeats, wallet), dtype="f"
        )
        for name in ("compact", "wallet")
    }


def reference(row):
    """Unavailable amounts stay missing. A zero would mean a different outcome."""
    profiles = row["v3_plus"]["by_nanoton"] or {}
    values = np.full((len(execution.SIZES), len(COLUMNS)), np.nan)
    eligible = np.zeros(len(values), dtype=bool)
    for index, key in enumerate(execution.KEYS):
        if (profile := profiles.get(key)) is not None:
            values[index] = [profile[field] for field in COLUMNS]
            eligible[index] = True
    return values, eligible
