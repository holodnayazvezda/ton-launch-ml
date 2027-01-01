"""One immutable conditional empirical model for the age-15 diagnostic."""

from __future__ import annotations

from model.engine.common.identifiers import HOME

OUT = HOME / "cash15"
MODEL = HOME.parent / "atoms.json.gz"
RECEIPT = OUT / "fit.json"
