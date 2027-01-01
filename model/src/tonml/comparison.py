from __future__ import annotations

from datetime import datetime, timezone

from .core import require
from .update import ID


def intervals(name):
    require(ID.fullmatch(name), "Invalid archive name")
    return tuple(
        int(
            datetime.strptime(t, "%Y%m%dT%H%M%SZ")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
        for t in name.split("_")
    )
