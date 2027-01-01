"""Build, verify and use immutable dated participant snapshots. Offline only.

    python3 -S -m tonml.pulse_daily --help

The three model variants share one snapshot and one first-minute role calculation.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from . import domain, entry_model, ladder, multihead
from . import participants as people
from . import pulse as network
from . import pulse_daily_store as storage
from . import pulse_memory as mem
from . import scenario_curve as curve
from .core import TON, encode, iso, read, require, utc
from .inference import decode
from .market import market_inputs
from .pulse_cli import amount
from .serving import boundary, records

VARIANTS = ("vote", "experience", "recent")
TRAINED = ("experience", "recent")


@dataclass(frozen=True, slots=True)
class _Ledger:
    """Keep the original participant transform, without exposing its mutable training state."""

    pending_cutoff: int
    span: int
    pin: str
    items: tuple
    totals: MappingProxyType
    as_creator: MappingProxyType
    as_buyer: MappingProxyType
    repeated: MappingProxyType
    co: MappingProxyType

    @classmethod
    def build(cls, until, span, rows, pin):
        state = people.Memory()
        state.advance(until, (m.history() for m in rows if m.t0 >= until - span))

        def roles(table):
            return MappingProxyType({k: MappingProxyType(v) for k, v in table.items()})

        return cls(
            state.pending_cutoff,
            span,
            pin,
            tuple((MappingProxyType(x), MappingProxyType(y)) for x, y in state.items),
            MappingProxyType(state.totals),
            roles(state.as_creator),
            roles(state.as_buyer),
            MappingProxyType(state.repeated),
            MappingProxyType(state.co),
        )

    def design(self, x):
        return people.Memory.design(self, x)

    def __deepcopy__(self, memo):
        # A copied batch can safely share the same immutable ledger.
        return self


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A fixed ledger. No operation advances its clock or admits the pending sidecar."""

    until: int
    issued_ns: int
    pin: str
    long: _Ledger = field(repr=False)
    short: _Ledger = field(repr=False)
    seen: frozenset = field(repr=False)

    def __post_init__(self):
        require(
            type(self.long) is type(self.short) is _Ledger
            and self.long.pin == self.short.pin == self.pin
            and self.long.pending_cutoff == self.short.pending_cutoff == self.until
            and self.long.span == mem.TRAIL
            and self.short.span == mem.RECENT
            and type(self.seen) is frozenset,
            "Unmatched participant snapshot clocks or mutable counters",
        )

    def context(self):
        return mem.Timeline.context(self)

    def status(self, t0):
        if self.until > mem.midnight(t0) or t0 - self.until > 2 * mem.DAY:
            return "history_out_of_range"
        if self.issued_ns > t0 * storage.d.NS:
            return "history_not_published"
        return "ok"

    def describe(self, x):
        require(self.status(x["t0"]) == "ok", "History unavailable at activation")
        require(people.tag(x["jetton"]) not in self.seen, "Repeated activated master")
        return mem.Timeline.describe(self, x)


def snapshot(archive):
    state = archive.state
    until = state.cutoff
    long = _Ledger.build(until, mem.TRAIL, state.active, archive.pin)
    short = _Ledger.build(until, mem.RECENT, state.active, archive.pin)
    return Snapshot(until, archive.issued_ns, archive.pin, long, short, state.seen)


def load_history(path, expected=None, *, sources=False):
    """Check all receipt links and file hashes once. Optionally replay every local source."""
    return snapshot(storage.open_archive(path, expected, sources=sources))


def models():
    """Only sealed weights and plans are needed on the inference host."""
    plan = read(mem.BASE / "plan.json", mem.PLAN)
    folder, meta = mem.release()
    require(
        plan["inputs"]["nnet"] == multihead.SEAL
        and plan["inputs"]["flow"] == domain.SEAL
        and plan["inputs"]["parent"] == network.SEAL
        and plan["cost"] == ladder.COST
        and plan["execution_allowed"] is False,
        "Different participant release",
    )
    result = {}
    for tag in TRAINED:
        relative = f"fits/{tag}/model.json"
        pin = meta["files"][relative]
        model = mem.validate(read(folder / relative, pin))
        require(
            model["tag"] == tag and model["fit_n"] == 22923 and model["cutoff"] == domain.FINAL,
            "Unexpected participant fit",
        )
        result[tag] = dict(model=model, pin=pin)
    return dict(models=result, plain=multihead.load("plain"))


def load(path, expected=None, *, sources=False):
    history = load_history(path, expected, sources=sources)
    return dict(history=history, history_pin=history.pin, **models())


def pins(batch):
    return dict(
        history=batch["history_pin"],
        release=mem.SEAL,
        plain=batch["plain"]["pin"],
        **{tag: batch["models"][tag]["pin"] for tag in TRAINED},
    )


def forecast(prefix, batch, *, amounts=(TON,)):
    """Return one pulse_memory-compatible result per method, including explicit refusal statuses."""
    boundary(prefix)
    amounts = tuple(amounts)
    require(
        0 < len(amounts) == len(set(amounts)) <= len(ladder.SIZES), "Specify distinct registered sizes"
    )
    for size in amounts:
        ladder.check_size(size)
    x = market_inputs(prefix)
    t0 = x["t0"]
    state = entry_model.state(prefix)
    history = batch["history"]
    require(
        type(history) is Snapshot
        and history.pin == batch["history_pin"]
        and history.until >= domain.FINAL,
        "Changed daily snapshot",
    )
    require(batch["plain"]["model"]["tag"] == "plain", "Incorrect vote reference")
    for tag in TRAINED:
        row = batch["models"][tag]
        model = row["model"]
        require(
            model["tag"] == tag
            and model["cutoff"] == domain.FINAL <= t0
            and sha256(encode(model, pretty=True)).hexdigest() == row["pin"],
            "Changed model or missing history",
        )
    basic = dict(
        jetton=x["jetton"],
        t0=t0,
        decision=iso(t0 + 60),
        accepted=False,
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        history_sha256=history.pin,
        history_issued_ns=history.issued_ns,
        training_cutoff=iso(domain.FINAL),
        age_entry=65,
        age_exit=245,
        cost_nanoton=ladder.COST,
        fit_n=model["fit_n"],
        offline_only=True,
        execution_allowed=False,
        verified_on_chain=False,
    )
    output = {}
    for method in VARIANTS:
        tag = "experience" if method == "vote" else method
        output[method] = dict(
            **basic, method=method, model_sha256=batch["models"][tag]["pin"], amounts=[]
        )
    output["vote"]["plain_sha256"] = batch["plain"]["pin"]

    def finish(status):
        for result in output.values():
            result["status"] = status
        return output

    if not curve.eligible(state, ladder.SIZES[0]):
        return finish("unavailable")
    status = history.status(t0)
    if status != "ok":
        return finish(status)
    context = history.context()
    require(
        context["until"] == history.until
        and (context["last_available"] is None or context["last_available"] <= history.until),
        "Unclosed participant outcomes",
    )
    for result in output.values():
        result["history"] = dict(
            **context, age_seconds=t0 - history.until, stale=history.until < mem.midnight(t0)
        )
    identity = people.interaction(
        dict(prefix["launch"], account=x["jetton"]),
        [dict(e, account=e["account"].upper()) for e in prefix["events"]],
    )
    require(identity["t0"] == t0 and identity["jetton"] == x["jetton"], "Mismatched first minute")
    extra, flags = history.describe(identity)
    heads = {tag: mem.components(batch["models"][tag]["model"], x, extra[tag]) for tag in TRAINED}
    plain = multihead.forecast(prefix, batch["plain"], amounts=amounts)
    require(
        plain["status"] == "ok" and plain["prefix_sha256"] == basic["prefix_sha256"],
        "Mismatched vote input",
    )
    for result in output.values():
        result["support"] = flags.copy()
    for size, other in zip(amounts, plain["amounts"], strict=True):
        ok = curve.eligible(state, size)
        require(other["amount_nanoton"] == size and other["eligible"] == ok, "Mismatched vote size")
        rates = {}
        if ok:
            rates = {tag: network.rates(x, size, heads[tag])[0] for tag in TRAINED}
            rates["vote"] = network.combine(rates["experience"], other["probabilities"])
        for method, result in output.items():
            result["amounts"].append(
                dict(amount_nanoton=size, eligible=ok, probabilities=rates.get(method))
            )
    return finish("ok")


def midnight(value):
    try:
        cutoff = utc(value[:10])
        require(iso(cutoff) == value, "Invalid UTC cutoff")
        return cutoff
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use YYYY-MM-DDT00:00:00Z in UTC") from exc


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    create = modes.add_parser("build", help="Advance one complete, sealed UTC Factory day")
    create.add_argument("--window", dest="windows", action="append", required=True, metavar="ID")
    create.add_argument("--cutoff", type=midnight, required=True, metavar="UTC")
    create.add_argument("--previous", type=Path)
    create.add_argument("--previous-sha256")
    create.add_argument("--out", type=Path, required=True)
    check = modes.add_parser("verify", help="Verify snapshot and calendar")
    predict = modes.add_parser(
        "forecast", help="Read verified history once and report offline probabilities"
    )
    for command in (check, predict):
        command.add_argument("--state", type=Path, required=True)
        command.add_argument("--sha256", help="Expected SHA-256 of manifest.json")
    check.add_argument("--sources", action="store_true", help="Reconstruct all days from local windows")
    predict.add_argument("--input", required=True, help="A minute JSON file or - for stdin")
    predict.add_argument("--jsonl", action="store_true")
    predict.add_argument("--variant", choices=(*VARIANTS, "all"), default="vote")
    predict.add_argument("--amounts", type=amount, nargs="+", default=[TON], metavar="TON")
    return parser


def main(args):
    if args.action == "build":
        archive = storage.build(
            cutoff=args.cutoff,
            windows=args.windows,
            out=args.out,
            previous=args.previous,
            previous_sha256=args.previous_sha256,
        )
        print(encode(storage.summary(archive), pretty=True).decode().strip())
    elif args.action == "verify":
        archive = storage.open_archive(args.state, args.sha256, sources=args.sources)
        print(
            encode(dict(**storage.summary(archive), sources_verified=args.sources), pretty=True)
            .decode()
            .strip()
        )
    else:
        batch = load(args.state, args.sha256)
        count = 0
        with nullcontext(sys.stdin.buffer) if args.input == "-" else open(args.input, "rb") as stream:
            for raw in records(stream, args.jsonl):
                forecasts = forecast(decode(raw), batch, amounts=args.amounts)
                result = forecasts if args.variant == "all" else forecasts[args.variant]
                print(encode(result, pretty=not args.jsonl).decode().strip(), flush=True)
                count += 1
        require(count, "No observations")


if __name__ == "__main__":
    parser = arguments()
    try:
        main(parser.parse_args())
    except (ValueError, TypeError, KeyError, OSError, EOFError) as exc:
        parser.error(str(exc))
