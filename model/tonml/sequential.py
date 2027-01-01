"""Audit which model was actually available before each activation. No timers or remote calls."""

from __future__ import annotations

import time
from hashlib import sha256
from pathlib import Path

from . import rolling, rolling_check
from .comparison import intervals
from .core import digest, encode, iso, read, require
from .dist_forward import check_time
from .update import NS, config, directory
from .verify import lines

PLAN = "aa4b81295fe3f4d75fcf4bf2a66ab2843e47986fd2bd9f7c38fdf90446d61325"
ASSETS = rolling.ASSETS + ("published.json",)


def design():
    plan = read(rolling.BASE / "sequential.json", PLAN)
    require(
        plan["frozen_weights"] == rolling_check.WEIGHTS
        and plan["model_plan"] == rolling.PLAN
        and plan["windows"] == config()["windows"]
        and plan["pilot"] == config()["pilot"],
        "Different sequence registration",
    )
    return plan


def publication(folder, *, before=None, full=True):
    """Distinguish model availability from the latest transaction seen in the training data."""
    folder = Path(folder).resolve()
    for file in ASSETS:
        require((folder / file).resolve() == folder / file, "Redirected published model")
    m, sha = rolling.load(folder)
    pub = read(folder / "published.json")
    ns = pub["built_at_ns"]
    sources = read(folder / "sources.json")
    require(
        type(ns) is int
        and m["cutoff"] * NS <= ns <= time.time_ns()
        and (before is None or ns < before)
        and sha == pub["model_sha256"]
        and pub["information_cutoff"] == iso(m["cutoff"])
        and pub["fit_n"] == m["fit_n"]
        and pub["calibration_n"] == m["calibration_n"]
        and pub["added"] == m["fit_n"] - 14315
        and pub["windows"]
        and pub["windows"] == [r["window"] for r in sources]
        and pub["windows"] == sorted(set(pub["windows"])),
        "Missing or premature model publication",
    )
    if full:
        check = rolling_check.verify_updated(folder)
        require(pub == dict(**check, built_at_ns=ns), "Rewritten publication")
    return (m, sha), dict(
        **pub,
        published_sha256=digest(folder / "published.json"),
        fit_sha256=digest(folder / "fit.json"),
    )


def expected(name):
    """The pilot is compulsory in the extra experiment. Failed feedback stays visible."""
    from .update import observations

    spec = design()
    if name not in spec["windows"]:
        return None, {}
    history = [[spec["pilot"]]]
    skipped = {}
    for previous in spec["windows"][: spec["windows"].index(name)]:
        src, rows = observations(previous)
        if (
            src["ready"]
            and not src["unknown_inputs"]
            and not src["unknown_outcomes"]
            and any(t["row"]["eligible"] for t in rows)
        ):
            history.append([*history[-1], previous])
        else:
            skipped[previous] = dict(
                cases=len(rows),
                unavailable=src["unknown_inputs"] + src["unknown_outcomes"],
                ready=src["ready"],
            )
    return history, skipped


def defaults(name):
    """Never start a registered outcome read without every required prior model."""
    plan = design()
    versions, _ = expected(name)
    if versions is None:
        return []
    sources = [plan["pilot"], *plan["windows"]]
    return [rolling.BASE / "updates" / plan["folders"][sources.index(w[-1])] for w in versions]


def resolved(folders, name, first):
    require(0 < len(folders) <= 64, "Pass one or more previous model publications")
    registered, skipped = expected(name)
    if registered is not None:
        require(len(folders) == len(registered), "Missing or unexpected publication in registered batch")
    bundles = [rolling_check.frozen()]
    log = []
    begin, stop = intervals(name)
    for folder in folders:
        bundle, note = publication(folder, before=first)
        source = read(Path(folder) / "sources.json")
        require(
            source and source[-1]["end"] <= begin and note["built_at_ns"] < stop * NS,
            "The sequence must not use the test interval",
        )
        if log:
            last = log[-1]
            n = len(last["windows"])
            require(
                note["built_at_ns"] > last["built_at_ns"]
                and note["windows"][:n] == last["windows"]
                and note["fit_n"] > last["fit_n"],
                "Updates must be chronological, cumulative and contain new training cases",
            )
        log.append(note)
        bundles.append(bundle)
    if registered is not None:
        plan = design()
        first_note = dict(
            **plan["initial_update"],
            published_sha256=plan["initial_published"],
            fit_sha256=plan["initial_fit"],
        )
        require(
            [x["windows"] for x in log] == registered and log[0] == first_note,
            "Expected the exact registered pilot and all subsequent eligible batches",
        )
        for version in log[1:]:
            prev = directory(version["windows"][-1]) / "learner/commitment.json"
            require(
                prev.is_file() and read(prev)["versions"] == log[: log.index(version)],
                "The preceding window used a different learner history",
            )
    return bundles, log, skipped


def active_at(t0, versions):
    """At the activation boundary a publication in the very same second is too late."""
    return sum(v["built_at_ns"] < t0 * NS for v in versions)


def selected(prefix, bundles, log):
    i = active_at(prefix["launch"]["activation_utc"], log)
    prediction = rolling.forecast(prefix, *bundles[i])
    return dict(**prediction, sequence_index=i, published_ns=log[i - 1]["built_at_ns"] if i else None)


def material(root, folders):
    core = read(root / "commitment.json")
    first = core["sealed_utc_ns"]
    require(
        core["window"] == root.name and core["prefixes_sha256"] == digest(root / "prefixes.jsonl"),
        "Different locked prefix stream",
    )
    bundles, log, skipped = resolved(folders, root.name, first)
    rows = [selected(p, bundles, log) for p in lines(root / "prefixes.jsonl")]
    require(
        len(rows) == len({r["jetton"] for r in rows}) == core["count"], "Incomplete learner coverage"
    )
    raw = b"".join(encode(r) for r in rows)
    receipt = dict(
        window=root.name,
        primary_sha256=digest(root / "commitment.json"),
        prefixes_sha256=core["prefixes_sha256"],
        rolling_sha256=bundles[0][1],
        estimates_sha256=sha256(raw).hexdigest(),
        versions=log,
        omitted_prior_windows=skipped,
        plan=PLAN if root.name in design()["windows"] else None,
        count=len(rows),
    )
    return raw, receipt, first


def verify(name):
    root = directory(name)
    path = root / "learner"
    for f in (path, path / "commitment.json", path / "estimates.jsonl", path / "models"):
        require(f.resolve() == f, "Redirected learning archive")
    saved = read(path / "commitment.json")
    folders = sorted((path / "models").iterdir())
    require(
        all(f.name == f"{j:02d}" and f.resolve() == f for j, f in enumerate(folders, 1)),
        "Incomplete learning archive",
    )
    raw, receipt, first = material(root, folders)
    check_time(root, first, saved["saved_ns"])
    require(
        saved == dict(**receipt, saved_ns=saved["saved_ns"])
        and (path / "estimates.jsonl").read_bytes() == raw,
        "Learner evidence changed",
    )
    return digest(path / "commitment.json")


def seal(name, runs):
    import ton_ml_window as archive

    root = directory(name)
    path = root / "learner"
    with archive.locked(root):
        if not (path / "commitment.json").is_file():
            archive.assert_no_history(root)
            folders = []
            for j, source in enumerate(runs, 1):
                folder = path / "models" / f"{j:02d}"
                for key in ASSETS:
                    original = Path(source).resolve() / key
                    require(original.resolve() == original, "Redirected learner asset")
                    archive.save(folder / key, original.read_bytes())
                folders.append(folder)
            raw, receipt, first = material(root, folders)
            archive.save(path / "estimates.jsonl", raw)
            receipt["saved_ns"] = time.time_ns()
            check_time(root, first, receipt["saved_ns"])
            archive.save(path / "commitment.json", encode(receipt, pretty=True))
        sha = verify(name)
        saved = read(path / "commitment.json")
        if runs:
            require(
                [r["published_sha256"] for r in saved["versions"]]
                == [digest(Path(r) / "published.json") for r in runs],
                "Cannot replace the learner during a resumed capture",
            )
        return sha
