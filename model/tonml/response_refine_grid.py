"""Counterfactual response bounds for eight TON amounts and three price limits. Never sends orders."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from . import response_bounds as rb
from . import response_grid as g
from . import response_refine as initial
from . import response_refine_engine as exact
from . import response_refine_grid_engine as engine
from . import response_refine_range as final
from . import response_refine_range_engine as cover
from .core import HOME, TON, digest, encode, put, read, require, save
from .pilot_execution_replay import Call
from .price_assess import unzip
from .rb_fresh_engine import FreshPath

BASE = HOME / "response_refine_grid"
PLAN = "b7c69eeb4d197bff2ac5f1de1a88d5d2b40225818101c6fec275646bf07fed2b"
SEAL = "0e5826540f916361c155422b9b430b96f31cdf42bd28306740bea8f0f5da445d"
ANCHOR = g.SIZES.index(TON) * len(g.CAPS) + g.CAPS.index(rb.CAP)
SIZES, CAPS, Cell = g.SIZES, g.CAPS, g.Cell


def design():
    spec = read(BASE / "plan.json", PLAN)
    g.design()
    final.design()
    inputs = dict(
        grid=g.SEAL,
        orders=rb.TAPE_SHA,
        curves=g.surface.j.o.c.TAPE_SHA,
        exact=initial.SEAL,
        anchor=final.SEAL,
    )
    budget = dict(
        states=exact.STATES,
        transitions=exact.TRANSITIONS,
        launch=exact.LAUNCH,
        brute=exact.BRUTE,
        boxes=cover.BOXES,
        rank_boxes=cover.RANK,
        launch_boxes=cover.LAUNCH,
    )
    require(
        spec["schema"] == "ton-response-refine-grid-1"
        and spec["inputs"] == inputs
        and spec["n"] == g.N == rb.N
        and spec["amounts"] == list(SIZES)
        and spec["caps"] == list(CAPS)
        and spec["clock"] == [rb.DECISION, rb.ENTRY, rb.EXIT]
        and spec["pair_cost_nt"] == g.COST == rb.COST
        and spec["execution_allowed"] is False
        and spec["budget"] == budget,
        "Response grid plan changed",
    )
    return spec


def one(path, *, reference=None):
    """24 original g.Cell objects in stake-major order for a verified ordered path through +245."""
    require(
        path.signal.get("exit_tie") in (0, 1)
        and path.signal.get("entry_tie") in (0, 1)
        and all(
            type(path.signal.get(f"{side}{age}")) is int for side in ("s", "r") for age in (60, 65, 245)
        ),
        "Missing post-observation coverage through the exit second",
    )
    return engine.one(path, reference=reference)


def project(proof, state, *, reference=None):
    """The caller must authorise the source, seal and completeness of the order list."""
    return one(FreshPath(proof, state), reference=reference)


def from_calls(state, requests, *, tail=(), failure=None, reference=None):
    """An authenticated list of eight order fields or Call objects. Preserve any unresolved suffix.

    Use a separately validated state and a fresh reference if the caller has resolved additional
    non-economic messages. The function itself does not skip, infer or resolve any messages.
    """
    raw = []
    calls = []
    for order in requests:
        if isinstance(order, Call):
            calls.append((len(raw), order))
            order = order[:8]
        require(len(order) == 8, "Supply eight original request fields or a verified Call")
        raw.append(tuple(order))
    path = FreshPath((state["jetton"], raw, list(tail), failure), state)
    require(all(path.calls[k] == call for k, call in calls), "Changed historical reserves")
    return one(path, reference=reference)


def anchor(cells, item):
    q = cells[ANCHOR]
    require(
        (q.low, q.high) == (item["low_nt"], item["high_nt"]) and q.ranks == item["ranks"],
        "Different 1 TON at +5% refinement",
    )


def reconstruct(*, historical=False, progress=False):
    """Use the compact verified tape only. The optional second check also authenticates strict labels."""
    design()
    tape = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    states = g.surface.j.o.c.rows()
    if historical:
        from . import response_grid_replay as old

        strict = iter(old.sizes.load_rows(size_nanoton=TON))
    checks = {s: Counter() for s in g.SIZES}
    result = bytearray()
    for n, (line, s, (asset, t, baseline), reference) in enumerate(
        zip(tape.splitlines(), states, g.rows(), final.rows(), strict=True), 1
    ):
        require(
            (asset, t) == (s["jetton"], s["t0"]) == (reference["jetton"], reference["t0"]),
            "Changed grid clock, order or identity",
        )
        proof = json.loads(line)
        path = FreshPath(proof, s)
        if historical:
            checked = old.Path(proof, s, next(strict))
            require(
                all(
                    getattr(path, k) == getattr(checked, k)
                    for k in ("calls", "states", "ages", "tail", "failure", "signal", "p")
                ),
                "Fresh adapter and historical input differ",
            )
            path = checked
        try:
            revised = engine.one(path, reference=baseline, checks=checks)
            anchor(revised, reference)
        except ValueError as exc:
            raise ValueError(f"Different launch #{n} {asset}") from exc
        result.extend(encode([asset, t, revised]))
        if progress and n % 1000 == 0:
            print(
                "Validated",
                n,
                "of",
                g.N,
                "conflicts",
                sum(c["conflicts"] for c in checks.values()),
                flush=True,
            )
    require(n == g.N and (not historical or next(strict, None) is None), "Incomplete historical sample")
    return bytes(result), {str(k): dict(v) for k, v in checks.items()}


def release():
    design()
    require(SEAL, "No published response refinement")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["n"] == g.N
        and card["fields"] == list(Cell._fields)
        and card["execution_allowed"] is False,
        "Unmatched response refinement",
    )
    return card


def report():
    return read(BASE / "report.json", release()["report"])


def dataset():
    card = release()
    file = BASE / "labels.jsonl.gz"
    require(
        file.is_file() and not file.is_symlink() and digest(file) == card["archive"],
        "Changed grid archive",
    )
    raw = unzip(file, g.LIMIT)
    require(sha256(raw).hexdigest() == card["raw"], "Changed grid payload")
    return raw


def rows():
    yield from g.payload(dataset())


def verify(*, sources=False):
    from . import response_refine_grid_stats as stats

    raw = dataset()
    doc = report()
    if sources:
        frozen, checks = reconstruct(historical=True)
        require(frozen == raw and checks == doc["checks"], "Source replay differs")
    require(stats.summary(raw, doc["checks"]) == doc, "Summary differs")
    return doc


def publish(*, projected=None):
    from . import response_refine_grid_stats as stats

    require(not SEAL and not (BASE / "seal.json").exists(), "Already frozen")
    design()
    raw, checks = projected if projected is not None else reconstruct(progress=True)
    doc = stats.summary(raw, checks)
    body = gzip.compress(raw, compresslevel=5, mtime=0)
    put(BASE / "labels.jsonl.gz", body)
    save(BASE / "report.json", doc)
    card = dict(
        plan=PLAN,
        n=g.N,
        fields=list(Cell._fields),
        execution_allowed=False,
        report=digest(BASE / "report.json"),
        archive=sha256(body).hexdigest(),
        raw=sha256(raw).hexdigest(),
    )
    save(BASE / "seal.json", card)
    print("SHA-256", digest(BASE / "seal.json"))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true", help="Recompute all reserve envelopes")
    parser.add_argument("--verify", action="store_true", help="Verify all cells and reports")
    parser.add_argument("--part", choices=("all", "held", "december"), default="held")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = verify(sources=args.sources) if args.verify or args.sources else report()
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        g.show(doc, args.part)


if __name__ == "__main__":
    main()
