"""Join the frozen participant ledger with whole, separately sealed TON Day windows.

All functions operate on local files. No raw public address is stored in a daily snapshot.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256

from . import domain, ladder, update
from . import participants as people
from . import pulse_memory as mem
from . import pulse_memory_data as md
from . import scenario_curve as curve
from .core import END, OBSERVE, TON, digest, encode, iso, read, require
from .inference import make_prefix
from .market import FACTORY, market_inputs
from .verify import lines

# Last transaction strictly before domain.FINAL in the checked Dec 24-27 native Factory chain.
# The later native tip can include transactions beyond that midnight.
ORIGIN = (126005975000005, "d50e04229aa77e09f912d8745929032019d8fd4c08b55af10582a6e1038b0510")
HEX = re.compile("[0-9a-f]{64}")
STAMP = "%Y%m%dT%H%M%SZ"
NS = 10**9


def pin(value):
    return type(value) is str and bool(HEX.fullmatch(value))


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def dates(name):
    require(type(name) is str and update.ID.fullmatch(name), "Expected a ton_day UTC window ID")
    return tuple(
        int(datetime.strptime(v, STAMP).replace(tzinfo=timezone.utc).timestamp())
        for v in name.split("_")
    )


def windows(names, cutoff):
    """Prove gap-free coverage by Factory time before opening any archive."""
    require(
        integer(cutoff, domain.FINAL + mem.DAY) and not cutoff % mem.DAY, "Expected a whole new UTC day"
    )
    cursor = cutoff - mem.DAY
    ordered = sorted(names, key=dates)
    for name in ordered:
        start, end = dates(name)
        require(
            start == cursor and cursor < end <= cutoff,
            f"Expected a contiguous Factory interval starting at {iso(cursor)}, got {name}",
        )
        cursor = end
    require(cursor == cutoff, f"Factory coverage stops at {iso(cursor)}, expected {iso(cutoff)}")
    return ordered


@dataclass(frozen=True, slots=True)
class Mark:
    master: str
    factory: int
    t0: int
    issuer: str
    external: int
    buyers: tuple
    turnover: int
    win: int
    loss: int

    def __post_init__(self):
        require(
            pin(self.master)
            and pin(self.issuer)
            and integer(self.factory, mem.DAY)
            and integer(self.t0, self.factory)
            and self.t0 < self.factory + OBSERVE
            and not mem.BLIND[0] <= self.factory < mem.BLIND[1]
            and not mem.BLIND[0] <= self.t0 < mem.BLIND[1]
            and integer(self.external)
            and integer(self.turnover)
            and integer(self.win)
            and integer(self.loss)
            and self.win + self.loss <= 1,
            "Bad archived activation clock, identity or outcome",
        )
        buyers = self.buyers
        require(
            isinstance(buyers, tuple)
            and len(buyers) == min(people.MAX_BUYERS, self.external)
            and all(
                isinstance(pair, tuple) and len(pair) == 2 and pin(pair[0]) and integer(pair[1])
                for pair in buyers
            )
            and len(set(k for k, _ in buyers)) == len(buyers)
            and self.issuer not in dict(buyers)
            and tuple(sorted(buyers, key=lambda z: (-z[1], z[0]))) == buyers,
            "Invalid outside buyer roster",
        )
        paid = sum(v for _, v in buyers)
        max_hidden = (self.external - len(buyers)) * (buyers[-1][1] if buyers else 0)
        require(paid <= self.turnover <= paid + max_hidden, "Bad buyer total")

    @classmethod
    def from_identity(cls, identity, factory, win, loss):
        return cls(
            people.tag(identity["jetton"]),
            factory,
            identity["t0"],
            identity["issuer"],
            identity["external"],
            tuple(map(tuple, identity["buyers"])),
            identity["turnover"],
            win,
            loss,
        )

    @classmethod
    def parse(cls, row):
        master, factory, t0, issuer, external, buyers, turnover, win, loss = row
        return cls(master, factory, t0, issuer, external, tuple(map(tuple, buyers)), turnover, win, loss)

    def json(self):
        return [
            self.master,
            self.factory,
            self.t0,
            self.issuer,
            self.external,
            self.buyers,
            self.turnover,
            self.win,
            self.loss,
        ]

    def key(self):
        return self.t0, self.master

    def history(self):
        return mem.prior_row(
            dict(
                jetton=self.master,
                t0=self.t0,
                issuer=self.issuer,
                external=self.external,
                buyers=self.buyers,
                turnover=self.turnover,
                period="daily",
            ),
            self.win,
            self.loss,
        )


def baseline():
    """Read only the old approved cohorts. Maturity at the first midnight is verified, not assumed."""
    folder, meta = mem.release()
    known = people.interactions()
    clock = md.requests()
    labels = read(folder / "fits/marks.json", meta["files"]["fits/marks.json"])
    require(
        len(labels) == 14315
        and len(known) == len(clock) == 14329
        and all(integer(i) and i < len(known) for i, _, _ in labels),
        "Different baseline roster",
    )
    rows = []
    for i, up, loss in labels:
        x = known[i]
        t0, factory = clock[x["jetton"]]
        require(
            t0 == x["t0"] and factory < domain.FINAL and t0 + END <= domain.FINAL,
            "Unverified baseline maturity",
        )
        rows.append(Mark.from_identity(x, factory, up, loss))
    seen = frozenset(people.tag(x["jetton"]) for x in known)
    require(
        len(seen) == len(known)
        and len({m.master for m in rows}) == len(rows)
        and max(f for _, f in clock.values()) == 1798413651
        and max(x["t0"] for x in known) + END <= domain.FINAL,
        "Incomplete native boundary",
    )
    return tuple(sorted(rows, key=Mark.key)), seen


def labelled(launch, flow, item):
    """Use only the first minute for roles. A later tape is used solely for the two 1 TON targets."""
    t0 = launch["activation_utc"]
    f = launch["factory_tx"]["chain_utc"]
    prefix = item["prefix"]
    x = market_inputs(prefix)
    require(
        item["covered"] is True
        and x["t0"] == t0
        and x["jetton"] == launch["account"]
        and f <= t0 < f + OBSERVE
        and launch["covered_seconds"] == curve.EXIT + 1
        and all(0 <= e["age_seconds"] <= curve.EXIT for e in flow)
        and make_prefix(launch, flow, FACTORY) == prefix,
        "Changed first minute or wrong coverage",
    )
    state = curve.from_events(launch, flow)
    require(
        curve.net(state, ladder.SIZES[0]) == item["net"]
        and curve.eligible(state, ladder.SIZES[0]) == (not x["no_entry"] and not x["graduated_60s"]),
        "Unexpected entry or 0.1 TON control price",
    )
    if not curve.eligible(state, ladder.SIZES[0]):
        return None, "unavailable"
    if not all(curve.eligible(state, amt) for amt in ladder.SIZES):
        return None, "limited"
    net = curve.net(state, TON)
    identity = people.interaction(launch, (e for e in flow if e["age_seconds"] < OBSERVE))
    return Mark.from_identity(
        identity, f, int(net is not None and 5 * net >= TON), int(net is None or 5 * net <= -TON)
    ), "eligible"


def link(previous, summary):
    """Continuity checks work through empty windows, including windows crossing UTC boundaries."""
    a, b = summary["previous"], summary["last"]
    if not summary["factory_transactions"]:
        require(a is b is None, "A transaction-free window changed the Factory chain")
        return previous
    require(
        isinstance(a, list)
        and isinstance(b, list)
        and len(a) == len(b) == 2
        and integer(a[0], 1)
        and integer(b[0], a[0] + 1)
        and pin(a[1])
        and pin(b[1])
        and tuple(a) == previous,
        f"Factory predecessor mismatch at {summary['window']}, expected {previous}, got {a}",
    )
    return tuple(b)


def factory_chain(source, factory, observed, excluded):
    """Bind every activated or aborted request to exactly one deployed Factory transaction."""
    index = {}
    statuses = Counter()
    previous = last = None
    t = source["start"]
    hashes = set()
    for tx in factory:
        when = tx["created_at"]
        after = [tx["lt"], tx["hash"]]
        before = [tx["prev_trans_lt"], tx["prev_trans_hash"]]
        require(
            integer(when, t)
            and when < source["end"]
            and integer(before[0])
            and integer(after[0], before[0] + 1)
            and pin(before[1])
            and pin(after[1])
            and after[1] not in hashes
            and (last is None or last == before),
            f"Broken Factory chain at {source['window']} LT {tx['lt']}",
        )
        hashes.add(after[1])
        previous = before if previous is None else previous
        last = after
        t = when
        state = tx["status"]
        statuses[state] += 1
        a = tx["destination"]
        if state == "deployed":
            require(a and a not in index, "Repeated deployment")
            index[a] = dict(chain_utc=t, lt=after[0], hash=after[1])
        else:
            require(state in ("failed", "other") and a is None, "Unrecognized deployment state")
    require(
        statuses["failed"] == source["failed_requests"]
        and statuses["deployed"] == source["deployments"]
        and len(observed) == source["count"]
        and len(excluded) == source["excluded"]
        and all(x["status"] == "activation_aborted" for x in excluded),
        "Incomplete Factory inventory",
    )
    for x in (*observed, *excluded):
        require(index.pop(x["jetton"], None) == x["factory_tx"], "Unmatched Factory deployment")
    require(not index, "Deployment lost during observation")
    return dict(previous=previous, last=last, factory_transactions=len(factory))


@dataclass(frozen=True, slots=True)
class Window:
    summary: dict
    rows: tuple
    seen: frozenset


def collect(name, expected=None):
    """Open one local closed window. update.observations verifies the original archived predictions."""
    root = update.directory(name)
    source, items = update.observations(
        name, None if expected is None else expected["commitment"], model_dir=update.stored_model(root)
    )
    count = source["count"]
    require(
        source["unknown_inputs"] == source["unknown_outcomes"] == 0
        and source["ready"] is bool(count)
        and len(items) == count,
        f"Unresolved input or outcome in {name}",
    )
    commit = read(root / "commitment.json", source["commitment"])
    inputs = read(root / "inputs.json", commit["inputs_sha256"])
    results = read(root / "results.json", source["results"])
    require(
        inputs["window"] == name == results["window"]
        and inputs["plan_sha256"] == commit["plan_sha256"]
        and results["first_minute_verified"] == count,
        "Changed archived observation",
    )
    if count:
        native = read(root / "manifest.json", results["manifest_sha256"])
        require(
            native == {k: v for k, v in results.items() if k not in ("inventory", "manifest_sha256")},
            "Different native archive",
        )
    else:
        require(not (root / "manifest.json").exists(), "Unexpected publication from empty window")

    def table(k, meta):
        path = root / (k + ".jsonl")
        rows = lines(path)
        require(digest(path) == meta["files"][path.name], f"Changed {path}")
        return rows

    factory = table("factory", inputs)
    obs = table("observations", inputs)
    omitted = table("exclusions", inputs)
    require(len(factory) == inputs["factory_transactions"], "Missing Factory transactions")
    chain = factory_chain(source, factory, obs, omitted)
    launches = table("launches", results)
    trades = defaultdict(list)
    for e in table("events", results):
        trades[e["account"]].append(e)
    observed = {r["jetton"]: r for r in obs}
    indexed = {s["row"]["jetton"]: s for s in items}
    require(len(launches) == len(indexed) == len(observed) == count, "Missing activation")
    rows = []
    seen = set()
    counts = Counter()
    for launch in launches:
        a = launch["account"]
        o = observed.pop(a)
        item = indexed.pop(a)
        key = people.tag(a)
        require(
            key not in seen
            and o["factory_tx"] == launch["factory_tx"]
            and o["activation_utc"] == launch["activation_utc"]
            and o["genesis"] == launch["activation_tx"]
            and o["prefix_sha256"] == sha256(encode(item["prefix"])).hexdigest(),
            "Revised prefix evidence",
        )
        seen.add(key)
        mark, kind = labelled(launch, trades.pop(a, []), item)
        counts[kind] += 1
        if mark is not None:
            rows.append(mark)
    require(not trades and not observed and not indexed, "Unpaired launch or trades")
    report = dict(
        **source,
        **chain,
        eligible=counts["eligible"],
        limited=counts["limited"],
        unavailable=counts["unavailable"],
    )
    require(expected is None or expected == report, f"Different archived window {name}")
    return Window(report, tuple(sorted(rows, key=Mark.key)), frozenset(seen))
