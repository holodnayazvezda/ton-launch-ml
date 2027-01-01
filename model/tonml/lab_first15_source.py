"""Matched historical Uranus +15 and +30 market, experience and payout records."""

from __future__ import annotations

import argparse
import gzip
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import lab_early_clock as clocks
from . import lab_early_delay as adapter
from . import lab_early_features as features
from . import lab_early_fit as fit
from . import lab_early_memory as memory
from .core import END, HOME, ROOT, TON, digest, encode, iso, read, require, utc
from .price_assess import unzip

BASE = HOME / "lab_first15_source"
PLAN = "07325afa76116d5040e5a55a56b1c3164edf4b8cc2700695a0e93ba96fe17f5d"
CLOCKS = "data/ton_ml/lab_early_clock/seal.json"
MARKET = "data/ton_ml/lab_early_features/seal.json"
PEOPLE = "data/ton_ml/lab_early_memory/seal.json"
PROTECTED = utc("2026-12-28")
AGES = (15, 30)
TIMES = {15: (15, 20, 75, 80, 200), 30: clocks.EARLY}
LAWS = (clocks.ORDINARY, clocks.PAYOUT)
DATA = BASE / "rows.jsonl.gz"
RAW_LIMIT = 140_000_000


def design():
    p = read(BASE / "plan.json", PLAN)
    clocks.design()
    features.plan()
    memory.plan()
    scheduled = [p["candidate_clock"], p["reference_clock"], p["solver_clock"]]
    require(
        all(digest(ROOT / path) == pin for path, pin in p["sources"].items())
        and p["execution_allowed"] is False and p["historical_only"] is True
        and scheduled == [list(TIMES[15]), list(TIMES[30]), list(clocks.ORIGINAL)]
        and p["latest_maturity_exclusive"] == iso(PROTECTED)
        and p["population"] == clocks.N == features.ROWS == memory.ROWS and p["held"] == clocks.N_TEST
        and p["stake_nanoton"] == TON and p["maturity_age"] == END
        and p["cap_bps"] == clocks.rb.CAP == features.strict.CAP
        and p["round_trip_nanoton"] == clocks.rb.COST == features.strict.COST,
        "Changed early 15s source protocol",
    )
    return p


def nominal_translation(cuts):
    offset = clocks.ORIGINAL[0] - cuts[0]
    require(tuple(t + offset for t in cuts) == clocks.ORIGINAL, "Expected the exact constant clock shift")

    def to_nominal(age):
        require(type(age) is int and 0 <= age <= cuts[-1], "Request outside the source payoff horizon")
        return age + offset

    return to_nominal


def market(launch, observed, age):
    require(type(age) is int and age in AGES, "Unsupported early observation")
    x, ref, offered = features.e.inputs(launch, observed, age, "relative")
    state = features.strict.entry_model.state({"launch": launch, "events": observed})
    require(
        int(state["graduated_60s"]) == int(x["graduated_60s"])
        and offered == features.strict.entry_model.c.eligible(state, TON),
        "Market vector and exact quote use different observed state",
    )
    if not offered:
        return None
    if not ref:
        require(x["no_entry"] and not x["graduated_60s"], "Unexpected dust quote fallback")
        x = dict(x, no_entry=0)
    return features.check_observation(features.strict.before(x, state))


def identity(payload):
    launch, events, age = memory.e._validated(payload)
    require(age in (*AGES, 60), "Unsupported authentic buyer prefix")
    return memory.people.interaction(launch, [dict(event, account=event["account"].upper()) for event in events])


def participant_records(plan):
    spec = memory.plan()
    history_root, proof = memory.mem.release()
    archive_rows = memory.people.interactions()
    archive = {r["jetton"].upper(): r for r in archive_rows}
    factory = {a.upper(): dates for a, dates in memory.inputs.requests().items()}
    require(archive.keys() == factory.keys() and len(archive) == plan["population"], "Different Factory roster")
    original = memory.load(expected=plan["sources"][PEOPLE])
    # The frozen marks are ordinal references to this exact sealed list of v3.1
    # interactions. No wider domain data or legacy examples are needed here.
    mark_name = "fits/marks.json"
    marks = read(history_root / mark_name, spec["marks_sha256"])
    require(spec["marks_sha256"] == proof["files"][mark_name] and len(marks) == memory.R1_ROWS,
            "Changed v3.1 participant outcome provenance")
    previous = -1
    mature = []
    for i, win, loss in marks:
        require(type(i) is int and previous < i < len(archive_rows), "Unordered or wrong memory mark identity")
        previous = i
        donor = archive_rows[i]
        require(donor["t0"] + END < PROTECTED, "Memory donor outside authorized maturity")
        mature.append(memory.mem.prior_row(donor, win, loss))
    history = memory.mem.Timeline(mature)
    raw_digest = sha256()
    clipped = {}
    for raw in memory.source.raw_minutes():
        raw_digest.update(encode(raw))
        full = identity(raw)
        asset = full["jetton"].upper()
        require(asset in archive and asset not in clipped, "Unregistered or repeated authentic first minute")
        canonical = dict(archive[asset], jetton=asset)
        require(full == {k: canonical[k] for k in full}, "The verified minute's issuer or buyers differ")
        observed = {age: identity(memory.e.truncate(raw, age)) for age in AGES}
        p, q = (observed[age] for age in AGES)
        require(
            (p["jetton"], p["t0"], p["issuer"]) == (q["jetton"], q["t0"], q["issuer"])
            == (asset, full["t0"], full["issuer"])
            and p["external"] <= q["external"] <= full["external"]
            and p["turnover"] <= q["turnover"] <= full["turnover"],
            "The +15 participant view extends beyond an observed prefix",
        )
        clipped[asset] = observed
    require(clipped.keys() == archive.keys() and raw_digest.hexdigest() == spec["raw_minutes_sha256"],
            "Different raw minute inventory")
    prior, counts = {}, Counter()
    members = set()
    for asset in sorted(clipped, key=lambda a: (archive[a]["t0"], a)):
        observed = clipped[asset]
        t0, factory_utc = factory[asset]
        until = memory.mem.midnight(t0)
        key = sha256(asset.encode()).hexdigest()
        known = original.pop(key)
        require(
            t0 == known["t0"] == observed[15]["t0"]
            and until == known["history_until"] < factory_utc == known["factory_utc"] <= t0
            and t0 + END < PROTECTED,
            "Wrong Factory or participant maturity clock",
        )
        if until != history.until:
            history.advance(until)
            last_available = history.context()["last_available"]
            require(last_available is None or last_available <= until, "Immature buyer history")
            members = {r["jetton"].upper() for r, _ in history.long.items}
            counts["cutoffs"] += 1
        require(asset not in members, "Current token leaked into participant memory")
        experience = {}
        for age in AGES:
            experience[str(age)], flag = memory._experience(observed[age], history)
            for k, present in flag.items():
                counts[f"{age}/{k}"] += int(bool(present))
        require(
            memory._same_bits(experience["30"], known["30"])
            and experience["15"][:3] == experience["30"][:3],
            "Different frozen +30 experience or creator baseline",
        )
        counts["different_15_30"] += not memory._same_bits(experience["15"], experience["30"])
        prior[key] = {"experience": experience, "factory_utc": factory_utc,
                      "history_until": until, "t0": t0}
    require(len(prior) == plan["population"] and not original, "Incomplete authentic buyer join")
    return prior, dict(counts)


def replay_age(path, clean, payout, original_claims, minute, age, oracle, proof_counts):
    cuts = TIMES[age]
    signal = adapter.context(path, clean, minute, cuts)
    to_nominal = nominal_translation(cuts)
    active = adapter.checked_path(path, signal, cuts, to_nominal)
    alternate, proof, surviving, treatment = adapter.settlement(clean, payout, active, original_claims, cuts, to_nominal)
    labels = clocks.ep.portable.one(active, alternate, proof)
    launch, observed = features.source.restore(minute, age)
    observation = market(launch, observed, age)
    state = features.strict.entry_model.state({"launch": launch, "events": observed})
    eligible, _, _, _, (cap,) = features.strict.entry_model.context(state, TON, ((105, 100),))
    expected = cap if eligible else (None, False, None)
    entry_n = len(active.indices(clocks.ORIGINAL[1]))
    for trial in labels:
        require(
            trial.outcome.allowed == eligible == active.eligible == (observation is not None)
            and trial.outcome.entries == entry_n
            and all((cell.min_out, cell.visible, cell.blocked) == expected for cell in (trial.early, trial.late))
            and trial.early.ranks == entry_n * len(active.indices(clocks.ORIGINAL[3]))
            and trial.late.ranks == entry_n * len(active.indices(clocks.ORIGINAL[4])),
            "Quote state or execution ranks differ from the filtered prefix",
        )
    if observation is not None:
        require((observation["visible"], observation["blocked"]) == expected[1:], "Inconsistent raw feature quote")
    oracle(path, (), labels.ordinary.outcome, proof_counts[clocks.ORDINARY])
    if alternate is not None:
        oracle(clean, surviving, labels.conditional.outcome, proof_counts[clocks.PAYOUT])
    else:
        require(labels.ordinary == labels.conditional, "Unverified payout used by the earlier horizon")
    tied = {str(t): int(bisect_left(path.ages, t) != bisect_right(path.ages, t)) for t in cuts}
    return labels, observation, treatment, tied


def replay(task, expected, observation, context, oracle, metrics):
    minute, signal, raw_tape, row, old, paid, period, creator = task
    asset = signal["jetton"]
    key = sha256(asset.upper().encode()).hexdigest()
    t0 = minute["t0"]
    require(
        key == expected["key"] == old.key == paid.key and asset == minute["jetton"]
        and (period, creator) == (expected["period"], expected["creator"])
        and t0 == old.t0 == paid.t0 == signal["t0"] == expected["t0"] == observation["t0"] == context["t0"]
        and t0 + END < PROTECTED and clocks.rb.allowed(t0)
        and signal["parameters"] == minute["parameters"]
        and clocks.before(minute["events"], 60) == (signal["s60"], signal["r60"], bool(signal["graduated_60s"])),
        "Mismatched or unapproved canonical stage inputs",
    )
    path = clocks.af.FreshPath(json.loads(raw_tape), signal)
    clean = clocks.af.FreshPath((asset, row["records"], [], None), signal) if row is not None else None
    original_claims = clocks.ep.portable.evidence(path, clean, row) if clean is not None else ()
    published = clocks.ep.portable.Pair(*(clocks.trial(expected, 30, law) for law in LAWS))
    outputs = {}
    for age in reversed(AGES):
        try:
            outputs[age] = replay_age(path, clean, row, original_claims, minute, age, oracle[age], metrics[age])
        except (ValueError, IndexError, TypeError) as err:
            raise ValueError(f"Age +{age} replay mismatch at key {key[:12]}: {err}") from err
    previous, base_market, prior_payment, _ = outputs[30]
    require(previous == published and base_market == observation["30"]
            and (prior_payment == "checked") == expected["payments_used"], "Frozen +30 trial or observation changed")
    record = {k: expected[k] for k in ("key", "t0", "period", "creator")}
    record.update({
        **context, "available": t0 + END,
        "features": {str(age): outputs[age][1] for age in AGES},
        "settlement": {str(age): outputs[age][2] for age in AGES},
        **{str(age): outputs[age][0] for age in AGES},
    })
    return record, {str(age): outputs[age][3] for age in AGES}


def trial(row, age, law=clocks.PAYOUT):
    """Decode the adaptive and fixed early/late results for one immutable clock."""
    require(type(age) is int and age in AGES and law in LAWS, "Unsupported decision time or payoff law")
    return clocks.viewed(row[str(age)][int(law == clocks.PAYOUT)])


def cases(panel, age, *, common=False):
    """Build the existing early-fit Case type from either clock, preserving row order."""
    require(type(age) is int and age in AGES and type(common) is bool, "Unsupported cohort")
    result = []
    for item in panel.values():
        obs = item["features"][str(age)]
        pair = trial(item, age)
        q = pair.outcome
        require((obs is not None) == q.allowed, "Causal quote and target availability differ")
        if obs is None or (common and any(item["features"][str(a)] is None for a in AGES)):
            continue
        targets = tuple(fit.net.v.label({"status": y.status, "low_nt": y.low, "high_nt": y.high}) for y in pair)
        require(
            obs["blocked"] == pair.early.blocked == pair.late.blocked
            and obs["visible"] == pair.early.visible == pair.late.visible
            and (not obs["blocked"] or all(y in (0, 1) for y in targets))
            and clocks.flag(q) == fit.net.v.MATRIX[targets[0]][2],
            "Impossible early decision or mismatched response categories",
        )
        result.append(fit.Case(item["key"], item["t0"], item["period"], item["creator"], obs, q, targets))
    return result


def load(*, expected):
    """Load sealed historical rows keyed by SHA-256 of the uppercase jetton account."""
    plan = design()
    require(isinstance(expected, str) and len(expected) == 64, "An exact dataset seal pin is required")
    seal = read(BASE / "seal.json", expected)
    report = read(BASE / "report.json", seal["report"])
    raw = unzip(DATA, RAW_LIMIT)
    require(
        seal["plan"] == report["plan"] == PLAN
        and seal["code"] == digest(__file__)
        and not (seal["execution_allowed"] or report["execution_allowed"])
        and seal["rows"] == report["rows"] == sha256(raw).hexdigest()
        and seal["gzip"] == digest(DATA)
        and seal["reference_clock_seal"] == plan["sources"][CLOCKS],
        "Changed early 15s release",
    )
    panel = {}
    for line in raw.splitlines():
        row = json.loads(line)
        identity = row["key"]
        require(
            identity not in panel and len(identity) == 64
            and row["available"] == row["t0"] + END < PROTECTED
            and row["history_until"] == memory.mem.midnight(row["t0"]) < row["factory_utc"] <= row["t0"]
            and set(row["features"]) == set(row["experience"]) == set(row["settlement"]) == {str(age) for age in AGES},
            "Changed early row, chronology or quote fields",
        )
        for age in map(str, AGES):
            row["features"][age] = features.check_observation(row["features"][age])
            row["experience"][age] = memory._vector(row["experience"][age])
        panel[identity] = row
    require(len(panel) == report["n"] == plan["population"], "Different decoder population")
    return panel


def blank_scope():
    return {
        "n": 0, "quote_intersection": Counter(),
        "results": {str(age): {law: Counter() for law in LAWS} for age in AGES},
        "matched_quote_results": {str(age): {law: Counter() for law in LAWS} for age in AGES},
    }


def accumulate(scope, row):
    scope["n"] += 1
    obs = row["features"]
    first, previous = (obs[str(a)] for a in AGES)
    match = first is not None and previous is not None
    pattern = ("both" if match else "only_15" if first is not None else "only_30" if previous is not None else "neither")
    scope["quote_intersection"][pattern] += 1
    scope["quote_intersection"]["both_unblocked"] += int(match and not first["blocked"] and not previous["blocked"])
    for age in map(str, AGES):
        for law, trial in zip(LAWS, row[age], strict=True):
            q = trial.outcome
            status = {
                q.status: 1,
                "quoteable": int(q.allowed),
                "confirmed_up20": clocks.flag(q),
                "confirmed_severe": int(q.high is not None and 5 * q.high <= -TON),
                "blocked": int(obs[age] is not None and obs[age]["blocked"]),
                "visible": int(obs[age] is not None and obs[age]["visible"]),
            }
            scope["results"][age][law].update(status)
            if match:
                scope["matched_quote_results"][age][law].update(status)


def compute(plan, stream):
    people, participant_stats = participant_records(plan)
    market30 = features.load(expected=plan["sources"][MARKET])
    frozen = {row["key"]: row for row in clocks.load(expected=plan["sources"][CLOCKS])}
    require(frozen.keys() == people.keys() == market30.keys(), "Mismatched market, payoff or memory roster")
    oracle = {age: adapter.physical_oracle(TIMES[age]) for age in AGES}
    checks = {age: {law: Counter() for law in LAWS} for age in AGES}
    payments = {str(age): Counter() for age in AGES}
    tied = {str(age): Counter() for age in AGES}
    scopes = defaultdict(blank_scope)
    raws, n, latest = sha256(), 0, 0
    with gzip.GzipFile(filename="", mode="wb", fileobj=stream, compresslevel=5, mtime=0) as output:
        for task in clocks.jobs():
            key = task[4].key
            row, ranks = replay(task, frozen.pop(key), market30.pop(key), people.pop(key), oracle, checks)
            latest = max(latest, row["available"])
            period = row["period"]
            accumulate(scopes["all"], row)
            if period is not None:
                accumulate(scopes["held"], row)
                accumulate(scopes[f"fold/{period}"], row)
                if period.startswith("dec"):
                    accumulate(scopes["held_december"], row)
            for age in map(str, AGES):
                payments[age][row["settlement"][age]] += 1
                tied[age].update(ranks[age])
            serialized = encode(row)
            raws.update(serialized)
            output.write(serialized)
            n += 1
            if n % 2000 == 0:
                print("Matched launches", n, flush=True)
    require(not frozen and not people and not market30 and n == plan["population"]
            and scopes["held"]["n"] == plan["held"], "Incomplete pre-Dec28 dataset")
    for age, assessment in checks.items():
        for law, stats in assessment.items():
            expected = n if law == clocks.ORDINARY else payments[str(age)]["checked"]
            require(
                sum(v for k, v in stats.items() if k.startswith("skipped_") or k == "checked") == expected
                and stats["checked"] == stats["closed"] + stats["unverified_rows"] and stats["checked"] > 0,
                "Incomplete audit of short physical rank paths",
            )
    return {
        "plan": PLAN, "execution_allowed": False, "historical_only": True,
        "n": n, "last_maturity_utc": iso(latest), "rows": raws.hexdigest(),
        "reference_full_trial_parity": n, "reference_market_feature_parity": n, "reference_memory_parity": n,
        "short_path_audit": {str(age): stats for age, stats in checks.items()},
        "same_second_placements": tied, "settlement": payments, "participant_statistics": participant_stats,
        "market_columns": list(features.COLUMNS), "experience_columns": list(memory.COLUMNS),
        "scopes": scopes,
    }


def deliver(build):
    from ton_ml_window import save

    plan = design()
    with TemporaryDirectory(prefix=".first15-", dir=BASE) as folder:
        path = Path(folder) / DATA.name
        with path.open("wb") as stream:
            report = compute(plan, stream)
        body = encode(report, pretty=True)
        seal = {
            "plan": PLAN, "execution_allowed": False, "historical_only": True, "code": digest(__file__),
            "report": sha256(body).hexdigest(), "rows": report["rows"], "gzip": digest(path),
            "reference_clock_seal": plan["sources"][CLOCKS],
        }
        if build:
            require(not (BASE / "seal.json").exists(), "Already sealed")
            save(BASE / "report.json", body)
            save(DATA, path.read_bytes())
            save(BASE / "seal.json", encode(seal, pretty=True))
        require(read(BASE / "seal.json") == seal and (BASE / "report.json").read_bytes() == body
                and digest(DATA) == seal["gzip"], "Different cold 15s panel replay")
    print("seal", digest(BASE / "seal.json"), flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for flag in ("build", "verify"):
        mode.add_argument("--" + flag, action="store_true")
    args = cli.parse_args()
    deliver(args.build)
