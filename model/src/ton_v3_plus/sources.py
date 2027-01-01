"""Location of the model parameters and address normalization."""

from __future__ import annotations

from hashlib import sha256

from tonml.core import DATA

HOME = DATA / "ton_fleet/model_v3_plus"


def ident(address):
    return sha256(address.upper().encode("ascii")).hexdigest()
