"""Shared on-disk contract. UTC seconds, integer nanotons, per-token raw jetton units."""

from __future__ import annotations

import json
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "weights"
HOME = DATA / "features"
TON = 1_000_000_000
OBSERVE = 60
PROJECTS = ("ton.fun", "blum", "gaspump", "memeslab", "uranus")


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


def arrays(filename: str, expected: str):
    """Check the same bytes NumPy will read. Never deserialize Python objects."""
    from io import BytesIO

    import numpy as np

    payload = (DATA / filename).read_bytes()
    require(sha256(payload).hexdigest() == expected, f"Unexpected weights: {filename}")
    return np.load(BytesIO(payload), allow_pickle=False)
