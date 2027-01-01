"""Check an extracted TON V3 archive, using only the Python standard library."""

from __future__ import annotations

import re
import sys
from hashlib import file_digest
from pathlib import Path


def verify(root):
    root = root.resolve(strict=True)
    control = root / "SHA256SUMS"
    if control.resolve() != control:
        raise ValueError
    items = control.read_text(encoding="utf-8").splitlines()
    seen = set()
    for row in items:
        stamp, rel = row.split("  ", 1)
        p = root / rel
        if (
            rel in seen
            or not re.fullmatch("[a-f0-9]{64}", stamp)
            or not p.is_relative_to(root)
            or p.resolve() != p
            or not p.is_file()
            or Path(rel).is_absolute()
            or p.relative_to(root).as_posix() != rel
        ):
            raise ValueError
        seen.add(rel)
        with p.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != stamp:
                raise ValueError
    if (
        not {
            "README.md",
            "model/ton_v2/kernel.py",
            "model/ton_v3/api.py",
            "model/ton_v3/runtime.py",
            "model/data/ton_fleet/model_v3/runtime/bundle.json",
            "scripts/legacy/TON-V3.command",
            "model/ton_v3_start.py",
            "scripts/legacy/verify_ton_v3.py",
            "model/ton_v2_start.py",
            "scripts/legacy/verify_ton_v2.py",
            "model/data/ton_fleet/model_v2/runtime/bundle.json",
        }
        <= seen
    ):
        raise ValueError
    return len(seen)


if __name__ == "__main__":
    try:
        count = verify(Path(__file__).resolve().parents[2])
        print("Контрольные суммы совпадают. Файлов", count)
    except (OSError, ValueError, RuntimeError):
        print("Комплект изменился или распакован не полностью.", file=sys.stderr)
        raise SystemExit(2) from None
