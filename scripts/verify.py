"""Portable integrity check of all bundled files, without importing model code."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path


def _inventory(home, expected):
    """Check a freshly extracted directory or clean clone, including hidden files."""
    directories = {
        parent.as_posix() for rel in expected for parent in Path(rel).parents if parent != Path(".")
    }
    pending = [home]
    while pending:
        parent = pending.pop()
        with os.scandir(parent) as entries:
            for entry in entries:
                path = Path(entry.path)
                name = path.relative_to(home).as_posix()
                if entry.is_symlink():
                    raise ValueError("Unexpected link")
                if entry.is_dir(follow_symlinks=False):
                    if name == ".git":
                        continue
                    if name not in directories:
                        raise ValueError("Unexpected directory")
                    pending.append(path)
                elif name not in expected or not entry.is_file(follow_symlinks=False):
                    raise ValueError("Unexpected file")


def verify(home, *, strict=False):
    home = home.resolve(strict=True)
    file = home / "SHA256SUMS"
    if file.is_symlink() or not file.is_file():
        raise ValueError
    seen = set()
    portable_names = set()
    for line in file.read_text("utf-8").splitlines():
        stamp, rel = line.split("  ", 1)
        p = home / rel
        if not (
            re.fullmatch("[0-9a-f]{64}", stamp)
            and rel not in seen
            and rel.casefold() not in portable_names
            and rel.casefold() != "sha256sums"
            and not any(part.casefold() == ".git" for part in Path(rel).parts)
            and ".." not in Path(rel).parts
            and "\\" not in rel
            and not Path(rel).is_absolute()
            and p.is_relative_to(home)
            and p.relative_to(home).as_posix() == rel
            and p.resolve() == p
            and p.is_file()
        ):
            raise ValueError
        with p.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != stamp:
                raise ValueError
        seen.add(rel)
        portable_names.add(rel.casefold())
    required = {
        "README.md",
        "BUILD.json",
        "docs/GUIDE.md",
        "docs/PIPELINE.md",
        "docs/API.md",
        ".gitattributes",
        ".gitignore",
        "docs/DATA.md",
        "docs/RESULTS.md",
        "docs/RESEARCH.md",
        "docs/COLLECTION.md",
        "configs/collector.example.toml",
        "configs/accounts.example.csv",
        "collectors/plan.py",
        "collectors/pages.py",
        "collectors/store.py",
        "collectors/worker.py",
        "collectors/transport.py",
        "collectors/demo.py",
        "scripts/collect.py",
        "scripts/discover.py",
        "scripts/audit_pipeline.py",
        "tests/pipeline_cases.py",
        "scripts/score_archive.py",
        "scripts/metrics.py",
        "scripts/package.py",
        "scripts/check_release.py",
        "TON-V3-Plus.command",
        "ton_v3_plus_start.py",
        "scripts/verify.py",
        "model/ton_v3_plus/portable.py",
        "model/ton_v3_plus/cli.py",
        "model/ton_v3_plus/review.py",
        "model/ton_v3_plus/exhibit.py",
        "model/ton_v3_plus/route_view.py",
        "model/ton_v3_plus/size_view.py",
        "model/ton_v3_plus/shape_view.py",
        "model/ton_v3_plus/weights.py",
        "model/ton_v3_plus/observer.py",
        "model/ton_v3_plus/paired.py",
        "model/ton_v3_plus/partition.py",
        "model/ton_v3_plus/grid.py",
        "model/ton_v3_plus/distribution.py",
        "model/ton_v3_plus/quantiles.py",
        "model/ton_v3_plus/cash_curve.py",
        "model/ton_v3_plus/local_api.py",
        "model/ton_v3_plus/local_demo.py",
        "model/ton_v3_plus/field_view.py",
        "model/ton_v3_plus/cash_view.py",
        "model/ton_v3_plus/demand_model.py",
        "model/ton_v3_plus/payoff.py",
        "model/data/ton_fleet/model_v3_plus/cash15/atoms.json.gz",
        "model/data/ton_fleet/model_v3_plus/cash15/fit.json",
        "model/data/ton_fleet/model_v3_plus/payoff/freeze.json",
        "model/data/ton_fleet/model_v3_plus/demand/fit.json",
        "model/data/ton_fleet/model_v3_plus/ordinal/derived.json.gz",
        "model/data/ton_fleet/model_v3_plus/distribution/forest.json.gz",
        "model/data/ton_fleet/model_v3_plus/distribution/report.json",
        "model/data/ton_fleet/model_v3_plus/runtime/release.json",
        "model/data/ton_fleet/model_v3_plus/audit.json",
        "model/data/ton_fleet/model_v3_plus/scores.npz",
        "model/data/ton_fleet/model_v3/runtime/bundle.json",
        "model/ton_v3/api.py",
        "model/ton_v2/kernel.py",
    }
    if not required <= seen:
        raise ValueError
    if strict:
        _inventory(home, seen | {"SHA256SUMS"})
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сверка файлов с контрольными суммами")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Для чистой копии также исключить все дополнительные файлы и папки кроме служебного каталога .git",
    )
    args = parser.parse_args()
    if sys.version_info < (3, 11):  # noqa: UP036
        parser.error("Нужен Python 3.11 или новее")
    try:
        n = verify(Path(__file__).resolve().parents[1], strict=args.strict)
        print(f"Контрольные суммы совпадают для {n} файлов.")
    except (OSError, ValueError, RuntimeError):
        msg = "Комплект повреждён или неполон."
        if args.strict:
            msg += " Для строгой проверки используйте новую распаковку без дополнительных файлов."
        print(msg, file=sys.stderr)
        raise SystemExit(2) from None
