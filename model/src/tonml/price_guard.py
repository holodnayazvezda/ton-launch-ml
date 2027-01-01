"""Local time and digest of the pre-noon control, independent of later training."""

from . import price as p
from .core import digest, read, require, utc

ISSUE = "4753ef514ac9511031cc45084d7adb7b957ab2a343919b8872cf7e233e2119c7"


def issued():
    doc = read(p.BASE / "first_forward.json", ISSUE)
    require(
        doc["plan"] == p.PLAN
        and doc["issued_ns"] < (utc("2026-12-28") + 43200) * 10**9
        and not doc["execution_allowed"]
        and doc["windows"] == ["20261228T120000Z_20261228T180000Z", "20261228T180000Z_20261229T000000Z"],
        "Unregistered controls",
    )
    from pathlib import Path

    for name, value in doc["price_code"].items():
        require(digest(Path(__file__).with_name(name + ".py")) == value, "Changed pre-noon code " + name)
    return doc
