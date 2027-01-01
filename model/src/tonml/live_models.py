"""Model choices shared by collection and the subsequent offline replay."""

from __future__ import annotations

from pathlib import Path

from . import adaptive, rolling
from .core import iso, put, read, require
from .mark_runtime import load_model, quote
from .serving import annotate, boundary
from .update import NS, stored_model

STUDIES = ("quote", "latest", "adaptive", "distribution", "rolling")
SNAPSHOT = ("fit.json", "model.json", "training_keys.jsonl", "training.jsonl")


def select(study, run=None):
    require(study in STUDIES, "Unsupported live study")
    require(
        run is None or study in ("rolling", "adaptive"), "Select adaptive or rolling to use an update"
    )
    if study == "rolling":
        from .rolling_check import frozen
        from .sequential import publication

        if run is None:
            return frozen()
        if read(Path(run) / "sources.json"):
            (m, sha), note = publication(run, full=False)
            return dict(m, publication=note), sha
        # A plain historical reproduction must match the released model.
        m, sha = rolling.load(run)
        require(sha == frozen()[1], "Different rolling release without publication data")
        return m, sha
    if study == "distribution":
        from .dist_model import load

        return load()
    return adaptive.load(run) if study == "adaptive" else load_model(latest=study == "latest")


def freeze(root, run, expected):
    """Use a fresh session's private copy. Never follow a changed model path during a replay."""
    if run is None:
        return
    is_rolling = read(Path(run) / "fit.json").get("plan") == rolling.PLAN
    folder = root / ("rolling_model" if is_rolling else "adaptive_model")
    folder.mkdir(exist_ok=False)
    require(folder.resolve() == folder, "Redirected model folder")
    assets = rolling.ASSETS if is_rolling else SNAPSHOT
    if is_rolling and read(Path(run) / "sources.json"):
        assets = (*assets, "published.json")
    for filename in assets:
        src = Path(run).resolve() / filename
        require(src.resolve() == src, "Redirected model asset")
        put(folder / filename, src.read_bytes())
    bundle = select("rolling" if is_rolling else "adaptive", folder)
    require(bundle[1] == expected, "Model changed during capture setup")


def original(root):
    marker = root / "scoring.json"
    cfg = read(marker) if marker.exists() else {"study": "quote"}
    snapshot = root / "rolling_model"
    run = stored_model(root)
    if snapshot.exists():
        require(
            snapshot.resolve() == snapshot
            and snapshot.is_dir()
            and cfg["study"] == "rolling"
            and run is None,
            "Ambiguous or redirected rolling model",
        )
        run = snapshot
    bundle = select(cfg["study"], run)
    if marker.is_file():
        require(
            bundle[1] == cfg["model_sha256"] and cfg["execution_allowed"] is False,
            "The session model has changed",
        )
        if cfg["study"] == "rolling" and "publication" in bundle[0]:
            note = bundle[0]["publication"]
            require(
                cfg.get("published_sha256") == note["published_sha256"]
                and note["built_at_ns"] < cfg["created_ns"],
                "The session predates the captured rolling model or its publication changed",
            )
    return bundle


def rolling_prediction(prefix, model, sha):
    note = model.get("publication")
    if note:
        built = note["built_at_ns"]
        require(
            prefix["launch"]["activation_utc"] * NS > built,
            "Activation before model publication. Use a previous release.",
        )
    estimate = rolling.forecast(prefix, model, sha)
    if note:
        estimate.update(
            information_cutoff=note["information_cutoff"],
            published_ns=built,
            published_at=iso(built // NS),
            valid_from=iso(built // NS + 1),
        )
    return estimate


def evaluate(prefix, bundle):
    boundary(prefix)
    if isinstance(bundle[0], tuple):
        return adaptive.predict(prefix, *bundle)
    if "rolling_plan" in bundle[0]:
        return rolling_prediction(prefix, *bundle)
    if "pool_mass" in bundle[0]:
        from .dist_model import forecast

        return forecast(prefix, *bundle)
    return annotate(prefix, quote(prefix, *bundle))
