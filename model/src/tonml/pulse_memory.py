from __future__ import annotations

from . import participants as people
from .core import require

TAGS = ("topology", "experience", "recent")
NETWORK = people.NETWORK
STRUCTURAL = tuple(
    k for k in NETWORK if "_prior_win" not in k and "_prior_risk" not in k
)
SHORT = tuple("week_" + k for k in NETWORK) + (
    "week_count",
    "week_share",
    "week_up",
    "week_loss",
)


def columns(tag):
    require(tag in TAGS, "Unknown memory study")
    return (
        STRUCTURAL
        if tag == "topology"
        else NETWORK
        if tag == "experience"
        else NETWORK + SHORT
    )
