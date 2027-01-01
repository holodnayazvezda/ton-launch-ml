"""Fixed, pre-activation wallet request set. No trade outcomes are read here."""

from __future__ import annotations

import gzip
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from tonml.core import DATA, digest, encode, read, require

HOME = DATA / "ton_fleet/model_v3_plus"
BASE = HOME / "origin"
SOURCE = DATA / "ton_fleet/dataset15/current/training.sqlite3"
REFERENCE = "b258bd9296d7b54d95f878fb4e436caeb478655c72342884f95fce0ec6139e0f"
COUNT = 3
WORKERS = 9


def ident(address):
    return sha256(address.upper().encode("ascii")).hexdigest()


def check_write(path: Path, raw: bytes):
    require(path.is_absolute() and path.resolve() == path, "Indirect path")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as file:
            file.write(raw)
    require(path.read_bytes() == raw, "Existing record differs")
    return digest(path)


def train_prefixes():
    require(digest(SOURCE) == REFERENCE, "Unexpected input database")
    with closing(
        sqlite3.connect(SOURCE.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.execute("pragma query_only=ON")
        db.execute("pragma trusted_schema=OFF")
        for key, t, text in db.execute(
            "select launch,t0,input_json from prefix15 order by t0,launch"
        ):
            px = json.loads(text)
            require(
                t == px["launch"]["activation_utc"]
                and key == ident(px["launch"]["account"]),
                "Different activation",
            )
            yield key, px


def recent_windows():
    folder = DATA / "ton_ml_windows"
    # Freeze exact historical membership. Future backfills must never silently
    # expand either the training wallet roster or the 439-row comparison.
    names = [
        "20261229T170000Z_20261229T230000Z",
        "20261229T230000Z_20261230T000000Z",
        "20261230T000000Z_20261230T060000Z",
        "20261230T060000Z_20261230T120000Z",
        "20261230T120000Z_20261230T140000Z",
        "20261230T140000Z_20261230T230000Z",
        "20261230T234500Z_20261231T001500Z",
        "20261231T001500Z_20261231T003000Z",
        "20261231T003000Z_20261231T013000Z",
        "20261231T013000Z_20261231T023000Z",
        "20261231T023000Z_20261231T033000Z",
        "20261231T033000Z_20261231T043000Z",
        "20261231T043000Z_20261231T053000Z",
        "20261231T053000Z_20261231T063000Z",
        "20261231T063000Z_20261231T073000Z",
        "20261231T073000Z_20261231T083000Z",
        "20261231T083000Z_20261231T093000Z",
        "20261231T093000Z_20261231T103000Z",
        "20261231T103000Z_20261231T113000Z",
        "20261231T113000Z_20261231T123000Z",
        "20261231T123000Z_20261231T133000Z",
        "20261231T133000Z_20261231T143000Z",
        "20261231T143000Z_20261231T153000Z",
        "20261231T153000Z_20261231T163000Z",
        "20261231T163000Z_20261231T173000Z",
        "20261231T173000Z_20261231T183000Z",
        "20261231T183000Z_20261231T193000Z",
        "20261231T193000Z_20261231T200000Z",
        "20261231T200000Z_20261231T203000Z",
        "20261231T203000Z_20261231T213000Z",
        "20261231T213000Z_20261231T223000Z",
        "20261231T223000Z_20261231T233000Z",
        "20261231T233000Z_20270101T003000Z",
        "20270101T003000Z_20270101T010000Z",
    ]
    stamps = {n: digest(folder / n / "inputs.json") for n in names}
    require(
        sha256(encode(stamps)).hexdigest()
        == "162609558b2df2639160aa1cfcb77a2f1b539728f1ccb4e1c8b648c0345465c7",
        "Historical window inventory changed",
    )
    for n in names:
        yield folder / n


def recent_prefixes():
    for path in recent_windows():
        inp = read(path / "inputs.json")
        f = path / "prefixes.jsonl"
        require(digest(f) == inp["files"][f.name], "Prefix check failed")
        with f.open() as stream:
            for px in map(json.loads, stream):
                yield ident(px["launch"]["account"]), px


def requests():
    moment = {}
    keys = set()
    sizes = []
    sources = []
    for prefixes, count in ((train_prefixes(), 14329), (recent_prefixes(), 439)):
        before = len(keys)
        for k, px in prefixes:
            require(k not in keys, "Duplicate launch")
            keys.add(k)
            t = px["launch"]["activation_utc"]
            require(px["through_utc_exclusive"] >= t + 15, "Incomplete observation")
            actors = {px["launch"]["request_sender"].upper()}
            for e in px["events"]:
                if 0 <= e["event_utc"] - t < 15 and e["side"] == "buy":
                    actors.add(e["trader"].upper())
            for addr in actors:
                require(
                    len(addr) == 66
                    and addr.startswith("0:")
                    and len(bytes.fromhex(addr[2:])) == 32,
                    "Wallet format",
                )
                moment[addr] = min(t, moment.get(addr, t))
        require(len(keys) - before == count, "Changed launch roster")
        sizes.append(len(moment))
        sources.append(count)
    require(sizes[0] == 5405, "Changed research cohort")
    jobs = [
        {
            "wallet": addr,
            "first": moment[addr],
            "key": ident(addr),
            "lane": j % WORKERS + 1,
        }
        for j, addr in enumerate(sorted(moment, key=ident))
    ]
    return jobs, sizes, sources


def plan():
    jobs, sizes, counts = requests()
    name = BASE / "roster.jsonl.gz"
    file_hash = check_write(
        name, gzip.compress(b"".join(encode(r) for r in jobs), mtime=0)
    )
    spec = {
        "version": 1,
        "chain": "TON",
        "platform": "Uranus v3.1",
        "source": REFERENCE,
        "cohorts": counts,
        "unique_cumulative": sizes,
        "roster": file_hash,
        "actors": "issuer and early buyers before +15, including no-trade activations",
        "method": "first 3 public account transactions strictly before first appearance on Uranus in this cohort",
        "cutoff": "first observed launch UTC second excluded",
        "endpoints": ["toncenter.com/api/v3/transactions"],
        "threads": WORKERS,
        "rows_per_wallet": COUNT,
        "execution_allowed": False,
    }
    return jobs, check_write(BASE / "plan.json", encode(spec, pretty=True))


if __name__ == "__main__":
    jobs, pin = plan()
    print(len(jobs), pin)
