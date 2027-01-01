"""Feed two frozen TON responses through the same worker as a normal collection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event

from . import store, worker
from .pages import decode, page, unpack
from .plan import DEFAULT_CONFIG, load, require
from .transport import Response

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "example"


def run(directory: Path, stop: Event, log=print):
    require(SAMPLE.is_dir(), "Для demo нужны файлы из collector/example.")
    plan = replace(load(DEFAULT_CONFIG), requests_per_second=100)
    output = directory / "demo.sqlite3"
    require(not directory.exists(), "Для примера нужен новый каталог.")
    fixture = {}
    for name in ("factory", "first"):
        raw = unpack((SAMPLE / (name + ".bin")).read_bytes())
        key = decode(raw)["transactions"][0]["account"]
        fixture[key] = (name, raw)

    def replay(work):
        require(work.offset == 0, "В примере должна быть одна страница.")
        raw = fixture[work.job.account][1]
        return Response(200, 0, page(work, raw))

    parts = []
    for shard in range(1, plan.shards + 1):
        path = directory / f"part-{shard:03}.sqlite3"
        code = worker.run(
            plan,
            shard,
            path,
            [(0, replay)] * plan.threads,
            stop,
            source="demo",
            log=log,
        )
        require(code == 0, "Офлайн-пример прерван.")
        parts.append(path)
    report = store.merge(plan, parts, output)
    for account, (name, expected) in fixture.items():
        dest = directory / f"{name}.json"
        store.export_page(plan, output, account, dest)
        require(expected == dest.read_bytes(), "Страница изменилась.")
    return {**report, "network_requests": 0}
