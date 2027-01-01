"""Local-only experimental estimate of +20% at every paired 5–10 s delay.

Use load(mode="published") with Factory and the closed prefix files to align with
ton_pattern_local. The optional pattern argument must equal a fresh local result.
The separate load(mode="r1") control uses only the original 28 Dec 00 UTC cutoff.
"""

from __future__ import annotations

import ton_resilient_model as _model

RELEASE = "fb982a95624e7c14d08b8db99fa4fd900d65089c9831ed9cc29d7f40d7ebbcf1"
ISSUED_NS = 1798629143113300000
RETENTION = "94587e9013e5223f7ba75de2b4d30531a076dedf0d092ba0c83d7d9ce9b5c66a"
R1 = "e8844ad11d3fc3a1c64e6e2407a47a79c120926ab56a2542a7c4f6febc9ad1b3"
PUBLISHED = _model.PUBLISHED
SCHEMA = _model.SCHEMA
AMOUNTS = _model.KEYS
SAFE = dict(_model.SAFE)
Reject = _model.Reject


def load(*, mode):
    """Return predict(factory_file, prefix_file, expected=None, *, pattern=None).

    Mode must be "published" or "r1". Only "published" offers predict.bundle()
    for one-pass paired output and accepts an optional existing pattern result.
    """
    return _model.load(mode=mode, release=RELEASE, issued_ns=ISSUED_NS)
