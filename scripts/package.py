"""Build the checksum list and a deterministic ZIP from reviewed, tracked files."""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import subprocess
import sys
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMS = "SHA256SUMS"
LIMIT = 48 * 1024**2
PRIVATE = {
    ".git",
    ".ssh",
    ".env",
    ".venv",
    "local",
    "private",
    "secrets",
    "__pycache__",
    "recordings",
}
EXCLUDED = (
    ".pem",
    ".key",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".log",
    ".p12",
    ".zip",
    ".pyc",
    ".pkl",
    ".pickle",
    ".bin.tmp",
    ".local.csv",
    ".local.toml",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stdin=subprocess.DEVNULL)


def tracked():
    paths = {}
    seen = set()
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        header, name = entry.decode().split("\t", 1)
        mode, _, stage = header.split()
        path = ROOT / name
        lowered = name.casefold()
        if (
            mode not in {"100644", "100755"}
            or stage != "0"
            or lowered in seen
            or any(c in name for c in "\r\n\t\\")
            or path.resolve() != path
            or not path.is_file()
            or path.stat().st_size >= LIMIT
            or set(Path(lowered).parts) & PRIVATE
            or path.name.startswith(".env")
            or lowered.endswith(EXCLUDED)
            or (
                lowered.startswith("configs/")
                and not lowered.endswith((".example.csv", ".example.toml"))
            )
        ):
            raise ValueError(f"Недопустимый путь, размер или режим файла {name!r}")
        paths[name] = int(mode, 8)
        seen.add(lowered)
    if SUMS not in paths or "model/ton_v3_plus/cli.py" not in paths:
        raise ValueError("Нужен индекс репозитория TON V3+.")
    return dict(sorted(paths.items()))


def manifest(entries):
    lines = []
    for name in entries:
        if name != SUMS:
            with (ROOT / name).open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            lines.append(f"{checksum}  {name}\n")
    return "".join(lines).encode("utf-8")


def pack(target: Path, entries):
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Для ZIP сначала зафиксируйте проверенную версию в Git.")
    if (ROOT / SUMS).read_bytes() != manifest(entries):
        raise ValueError("Устарел SHA256SUMS.")
    if target.exists() or target.is_symlink():
        raise ValueError("Файл назначения уже существует.")
    stamp = datetime.fromtimestamp(int(git("show", "-s", "--format=%ct", "HEAD")), UTC)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / "release.zip"
        with zipfile.ZipFile(path, "x") as archive:
            for name, mode in entries.items():
                entry = zipfile.ZipInfo("TON-V3-Plus/" + name, stamp.timetuple()[:6])
                entry.create_system = 3
                entry.external_attr = (stat.S_IFREG | stat.S_IMODE(mode)) << 16
                archive.writestr(entry, (ROOT / name).read_bytes(), zipfile.ZIP_DEFLATED, 6)
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Проверка ZIP не пройдена.")
            for line in archive.read("TON-V3-Plus/" + SUMS).decode().splitlines():
                expected, name = line.split("  ", 1)
                if hashlib.sha256(archive.read("TON-V3-Plus/" + name)).hexdigest() != expected:
                    raise ValueError("Содержимое изменилось во время сборки.")
        os.link(path, target)
    with target.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), target.name, sep="  ")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--update-manifest", action="store_true", help="Hash tracked paths in the working tree"
    )
    group.add_argument("--zip", type=Path, help="New archive path, from a clean Git checkout")
    args = parser.parse_args()
    entries = tracked()
    if args.update_manifest:
        data = manifest(entries)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / SUMS
            path.write_bytes(data)
            path.replace(ROOT / SUMS)
        print(f"SHA256SUMS · файлов {len(entries) - 1}")
    else:
        pack(args.zip, entries)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None
