"""Reproducible, read-only public evidence for one paired demonstration."""

from __future__ import annotations

from hashlib import sha256

from tonml.core import digest, encode, read, require

from .sources import HOME

OUT = HOME / "example_dual"
ITEMS = {
    "factory": ("pages", 132),
    "first": ("pages", 137),
    "second": ("age80/pages", 2),
}
SLOT = "20270101T044500Z_20270101T054500Z"


def decode(paths, hashes):
    import ton_final_core as core

    from . import second

    adapter = core.adapter()
    view = core.parse_pair(
        adapter, paths["factory"], paths["first"], (hashes["factory"], hashes["first"])
    )
    launch, events, _ = second.ingest(
        adapter,
        paths["factory"],
        paths["second"],
        (hashes["factory"], hashes["second"]),
    )
    prefix = view["prefix"]
    require(
        all(launch[k] == v for k, v in prefix["launch"].items())
        and prefix["through_utc_exclusive"] == launch["activation_utc"] + 15
        and len(prefix["events"])
        == len([q for q in events if q["event_utc"] < launch["activation_utc"] + 15])
        and all(
            all(late[k] == v for k, v in early.items())
            for early, late in zip(prefix["events"], events)
        ),
        "Two readings disagree at +15",
    )
    return {"first": view, "second": {"launch": launch, "events": events}}


def verify_inputs(expected):
    source = read(OUT / "input.json", expected)
    paths = {k: OUT / (k + ".bin") for k in ITEMS}
    require(
        all(digest(v) == source["pages"][k] for k, v in paths.items()),
        "Changed raw sample",
    )
    actual = decode(paths, source["pages"])
    require(encode(actual) == encode(source["inputs"]), "Normalized inputs changed")
    print("verified", sha256(encode(actual)).hexdigest())
