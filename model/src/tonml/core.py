"""Shared on-disk contract. UTC seconds, integer nanotons, per-token raw jetton units."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "weights"
HOME = DATA / "ton_ml"
TON = 1_000_000_000
SEED = 212112
OBSERVE = 60
ENTRY = 65
EXIT = 125
END = 1025
DUST = TON // 10
PROJECTS = ("ton.fun", "blum", "gaspump", "memeslab", "uranus")
PRIMARY = "rise20"
LABELS = (
    "both",
    PRIMARY,
    "vwap_up20",
    "peak2x",
    "peak4x",
    "peak11x",
    "fall20",
    "strict20",
)
FRESH_START, FRESH_END = "2026-12-24", "2026-12-28"


def utc(day):
    return int(
        datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    )


def iso(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def encode(obj, *, pretty=False):
    return (
        json.dumps(
            obj,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
        + "\n"
    ).encode()


def put(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        f.write(raw)
    Path(f.name).replace(path)


def save(path, obj):
    put(path, encode(obj, pretty=True))


from functools import lru_cache


@lru_cache(maxsize=1)
def _parameters():
    return json.loads((DATA / "parameters.json").read_bytes())


def read(path, sha=None):
    """Read a parameter block by its stable key and verify its canonical bytes."""
    key = Path(path).relative_to(DATA).as_posix()
    block = _parameters()[key]
    if sha:
        raw = json.dumps(
            block, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        require(sha256(raw).hexdigest() == sha, "Unexpected parameter block: " + key)
    return block
