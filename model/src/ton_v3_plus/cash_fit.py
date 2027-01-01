"""One immutable conditional empirical model for the age-15 diagnostic."""

from __future__ import annotations

from .sources import HOME

OUT = HOME / "cash15"
MODEL = HOME.parents[1] / "atoms.json.gz"
RECEIPT = OUT / "fit.json"
