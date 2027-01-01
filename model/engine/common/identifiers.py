"""Location of the model parameters and address normalization."""

from __future__ import annotations

from hashlib import sha256

from model.engine.common.artifacts import DATA

HOME = DATA / "forecast"


def ident(address):
    return sha256(address.upper().encode("ascii")).hexdigest()
