"""Bounded Dec 29 UTC check. Preserve the actual publication, clock and observed samples.

This module never starts a sampler and never opens a network connection.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from pathlib import Path

from . import rolling, rolling_check, sequential, sessions
from .comparison import intervals
from .core import DATA, HOME, digest, encode, iso, read, require
from .live_models import original
from .update import NS, directory, observations
from .verify import check_fields

BASE = HOME / "live_check"
PLAN = "24403b1882d1212e2b1246d9e6910488094fbaac9efcd40c19f4707dd34c67de"
DAY = "20261229T020000Z_20261229T080000Z"
START, END = intervals(DAY)
CAPTURE = DATA / "ton_ml_latency"
REVIEWS = DATA / "ton_ml_review"
UPDATES = rolling.BASE / "updates"


def plan():
    x = read(BASE / "plan.json", PLAN)
    check_fields(x, day=DAY, frozen_weights=rolling_check.WEIGHTS, sequence_plan=sequential.PLAN)
    return x


def slots():
    return [int(datetime.fromisoformat(x).timestamp()) for x in plan()["sessions"]]


def slot_id(start):
    tolerance = plan()["late_start_tolerance_seconds"]
    indexes = [i for i, t in enumerate(slots(), 1) if t <= start <= t + tolerance]
    require(len(indexes) == 1, "Not a preregistered sampling time")
    return indexes[0]


def save_once(path, record):
    require(path.resolve() == path and path.is_relative_to(BASE), "Redirected registration")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(record, pretty=True)
    try:
        with path.open("xb") as f:
            f.write(data)
    except FileExistsError:
        require(path.read_bytes() == data, "Cannot replace a previous registration")


def snapshot(frozen_ns):
    """Use every completed batch available strictly before 02 UTC, without inspecting Dec 29 inputs."""
    spec = sequential.design()
    require(
        intervals(spec["windows"][-1])[1] * NS < frozen_ns < START * NS,
        "Freeze before the sample day begins",
    )
    history = []
    skipped = {}
    folders = []
    for i, window in enumerate((spec["pilot"], *spec["windows"])):
        source, rows = observations(window)
        require(source["available_at"] * NS <= frozen_ns, "Window not yet ready at freeze")
        if not (
            source["ready"]
            and not source["unknown_inputs"]
            and not source["unknown_outcomes"]
            and any(r["row"]["eligible"] for r in rows)
        ):
            skipped[window] = dict(
                ready=source["ready"],
                count=len(rows),
                unknown_inputs=source["unknown_inputs"],
                unknown_outcomes=source["unknown_outcomes"],
            )
            continue
        history.append(window)
        folders.append(UPDATES / spec["folders"][i])
    # The pilot already has a fixed, published version. Its identity is part of the registration.
    require(folders and history[0] == spec["pilot"], "No initial publication")
    _, versions, _ = sequential.resolved(folders, DAY, frozen_ns)
    require(
        versions[0]["published_sha256"] == spec["initial_published"]
        and versions[0]["fit_sha256"] == spec["initial_fit"],
        "Unregistered initial publication",
    )
    for j, item in enumerate(versions):
        require(item["windows"] == history[: j + 1], "Incomplete cumulative fit")
        if j:
            require(
                read(directory(history[j]) / "learner/commitment.json")["versions"] == versions[:j],
                "Unmatched earlier weight history",
            )
    return dict(
        plan_sha256=PLAN,
        frozen_ns=frozen_ns,
        folders=[p.name for p in folders],
        versions=versions,
        skipped=skipped,
        model_sha256=versions[-1]["model_sha256"],
        publication_sha256=versions[-1]["published_sha256"],
        execution_allowed=False,
    )


def release(*, create=False, full=False):
    path = BASE / "release.json"
    if create and not path.exists():
        save_once(path, snapshot(time.time_ns()))
    doc = read(path)
    check_fields(doc, plan_sha256=PLAN, execution_allowed=False)
    require(
        doc["frozen_ns"] < START * NS
        and doc["versions"]
        and doc["folders"]
        and len(doc["versions"]) == len(doc["folders"])
        and all(n in sequential.design()["folders"] for n in doc["folders"]),
        "Wrong preregistered model selection",
    )
    require(
        doc["publication_sha256"] == doc["versions"][-1]["published_sha256"]
        and doc["model_sha256"] == doc["versions"][-1]["model_sha256"]
        and doc["versions"][-1]["built_at_ns"] < doc["frozen_ns"],
        "Changed frozen version",
    )
    if full:
        require(doc == snapshot(doc["frozen_ns"]), "Changed publication inputs")
    return doc


def read_registration(index):
    path = BASE / "slots" / f"{index:02}.json"
    doc = read(path)
    require(
        path.resolve() == path
        and doc["slot"] == index
        and re.fullmatch(sessions.PATTERN, doc["session"]),
        "Invalid sample registration",
    )
    return doc


def registered():
    return [
        read_registration(i)["session"]
        for i in range(1, len(slots()) + 1)
        if (BASE / "slots" / f"{i:02}.json").exists()
    ]


def capture_files(root):
    names = (
        "plan.json",
        "scoring.json",
        "requests.jsonl",
        "end.json",
        "report.json",
        "asof.jsonl",
        "later.jsonl",
        "paired_asof.jsonl",
        "paired_later.jsonl",
        "observations.jsonl",
        "scored.json",
    )
    paths = [root / name for name in names]
    # Empty samples do not generate scores.jsonl. Preserve raw network bytes as well.
    if (root / "scores.jsonl").exists():
        paths.append(root / "scores.jsonl")
    if (root / "pilot").exists():
        paths.extend(root / "pilot" / f for f in ("plan.json", "records.jsonl", "seal.json"))
        if "surface" in read(root/"pilot/plan.json"):
            from .live_grid import LOG, STATE
            paths.append(root/"pilot"/LOG)
            if read(root/"pilot/plan.json")["surface"]["daily_sha256"] is not None:
                paths.extend(root/"pilot/history"/f for f in STATE)
    paths += sorted((root / "wire").glob("[0-9][0-9][0-9][0-9].bin"))
    require(all(p.resolve() == p and p.is_file() for p in paths), "Missing or redirected sample file")
    return {p.relative_to(root).as_posix(): digest(p) for p in paths}


def session_clock(name, cfg, start, end, recorded):
    i = slot_id(cfg["first_utc"])
    require(
        datetime.fromtimestamp(cfg["first_utc"], timezone.utc).strftime("%Y%m%dT%H%M%SZ") == name,
        "Wrong sample name",
    )
    require(
        cfg["minutes"] == plan()["session_minutes"]
        and cfg["end_utc_exclusive"] == cfg["first_utc"] + 60 * cfg["minutes"]
        and cfg["created_utc_ns"] <= start <= cfg["first_utc"] * NS < end <= recorded < END * NS,
        "Sample duration or timestamps differ from the plan",
    )
    return i


def capture(name, *, create=False):
    require(re.fullmatch(sessions.PATTERN, name), "Wrong sample identifier")
    root = CAPTURE / name
    require(root.resolve() == root, "Redirected sample root")
    profile = release()
    cfg = read(root / "plan.json")
    entry = read(root / "scoring.json")
    end = read(root / "end.json")
    index = slot_id(cfg["first_utc"])
    path = BASE / "slots" / f"{index:02}.json"
    if not path.exists() and create:
        require(not (REVIEWS / name / "forecasts.json").exists(), "Do not register after reading labels")
        recorded = time.time_ns()
    else:
        recorded = read_registration(index)["recorded_ns"]
    session_clock(name, cfg, end["started_utc_ns"], end["completed_utc_ns"], recorded)
    check_fields(
        entry,
        study="rolling",
        model_sha256=profile["model_sha256"],
        published_sha256=profile["publication_sha256"],
        execution_allowed=False,
    )
    require(
        profile["frozen_ns"] < cfg["created_utc_ns"] <= entry["created_ns"] <= end["started_utc_ns"],
        "Late or missing deployment",
    )
    model, sha = original(root)
    require(
        model["publication"] == profile["versions"][-1] and sha == profile["model_sha256"],
        "Scanner used different release",
    )
    summary = sessions.summary(root, REVIEWS)
    info = dict(
        slot=index,
        session=name,
        plan=PLAN,
        release_sha256=digest(BASE / "release.json"),
        recorded_ns=recorded,
        model=sha,
        first_utc=cfg["first_utc"],
        end_utc_exclusive=cfg["end_utc_exclusive"],
        nominal=iso(slots()[index - 1]),
        start_delay_s=cfg["first_utc"] - slots()[index - 1],
        files=capture_files(root),
        pending_jobs=end["pending_jobs"],
        http_denial=end["permanent_http_denial"],
        launches=summary["launches"],
        errors=summary["errors"],
        timely=summary["timely"],
    )
    if create:
        save_once(path, info)
    require(info == read_registration(index), "Changed sampling evidence")
    return info, summary


def learners(explicit):
    doc = release(full=True)
    paths = [UPDATES / n for n in doc["folders"]]
    require(
        not explicit or paths == [Path(p).resolve() for p in explicit],
        "Use the entire frozen publication history",
    )
    return paths


def review_barrier(name):
    """Earlier sessions do not use this experiment's embargo."""
    require(re.fullmatch(sessions.PATTERN, name), "Wrong sample identifier")
    if name not in registered():
        path = CAPTURE / name / "plan.json"
        if not (name.startswith(DAY[:8]) and path.is_file()):
            return
        start = read(path)["first_utc"]
        if not any(t <= start <= t + plan()["late_start_tolerance_seconds"] for t in slots()):
            return
    root = directory(DAY)
    require(
        (root / "learner/commitment.json").is_file() and (root / "results.json").is_file(),
        "Wait for the registered six-hour archive before reviewing samples",
    )
    note = read(root / "learner/commitment.json")
    require(
        note["versions"] == release()["versions"] and note["saved_ns"] < time.time_ns(),
        "Incorrect batch publication history",
    )
    sequential.verify(DAY)
