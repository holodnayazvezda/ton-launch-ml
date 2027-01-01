"""Frozen forward protocol. All decisions about the independent sample are recorded before reading it."""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone

from .core import HOME, ROOT, OBSERVE, ENTRY, EXIT, END, DUST, PRIMARY, FRESH_START, FRESH_END
from .core import require, read, encode, digest, put, save
from .score import scores, monitor, predict_head

FRESH_ID="62c1be45053ffc518b334b1ab1af9632d17b3b4681fe618078962980bb4f1aa1"
LOCK=HOME/"frozen_1224"
PLAN=LOCK/"protocol.json"
SCRIPTS=("core.py","features.py","score.py","protocol.py")
CHOICES=("calibrated","curve")


def freeze(source=HOME/"research"):
    require(not PLAN.exists(),"Protocol already frozen. Refit in a separate directory.")
    dev=read(source/"native_development.json")
    selection=read(source/"selection.json")
    files={}
    for variant in CHOICES:
        path=source/("native_"+variant+".json")
        payload=read(path)
        require(payload["valid_from"]==FRESH_START and payload["variant"]==variant and
                payload["algorithm"]==selection["algorithm"] and payload["clock"]=="activation",
                "Native weights do not match selection")
        put(LOCK/path.name,path.read_bytes())
        files[variant]=dict(file=path.name,sha256=digest(LOCK/path.name))
    plan=dict(schema=1,created_utc=datetime.now(timezone.utc).isoformat(),main=dev["primary"],files=files,
              code={f:digest(ROOT/"tonml"/f) for f in SCRIPTS},
              primary=PRIMARY,expected_factory_launches=859,factory_candidates_sha256=FRESH_ID,
              start_factory_utc=FRESH_START,stop_factory_utc_exclusive=FRESH_END,
              study="Uranus TON mainnet v3.1 only. One row per activation, including zero activity.",
              anchors="Factory UTC for inclusion. Activation time defines t0. Only events in [0,60) are predictors.",
              observations_seconds=OBSERVE,dust_nanoton=DUST,buy_window=[ENTRY,EXIT],sale_window=[EXIT,END],
              target="Two or more distinct addresses with a qualifying sale at >= 1.2x the preceding buy VWAP.",
              missing_legs="Count as no joint event. Never infer return or loss if prices are missing.",
              metric="Average precision vs purchase volume in seconds 30–59. Brier and log loss for reliability.",
              reference="late_volume",secondary_references=["buyers","volume","other_buy"],
              sensitivity=["other variant, never reselect","drop most eventful day","per day","confirmed 20% without reference buyers"],
              watch="p_rise20>=.10 and p_both>=.45 and p_fall20_given_both<=.30. Exclude already graduated tokens.",
              economics=dict(position_nanoton=100000000,extra_cost_nanoton=6967256,decision=60,
                             entry=65,exit_primary=245,exit_sensitivity=965,simultaneous_limit=None,
                             scope="Separate counterfactual per signal. No capital compounding or wallet settlement.",
                             unresolved="Count separately with full loss of the outlay in a separate stress scenario."),
              holdout_use="Record scores before calculating outcomes. Changes after the first evaluation are exploratory.")
    save(PLAN,plan)
    print("Precommitted",digest(PLAN),dev["primary"],FRESH_START,FRESH_END)


def models():
    contract=read(PLAN)
    require(contract["factory_candidates_sha256"]==FRESH_ID and set(contract["files"])==set(CHOICES),
            "Wrong forward population")
    for name in SCRIPTS:
        require(digest(ROOT/"tonml"/name)==contract["code"][name],"Frozen inference changed: "+name)
    loaded={v:read(LOCK/contract["files"][v]["file"],contract["files"][v]["sha256"]) for v in CHOICES}
    return contract,loaded


def classify(bundle,x):
    p=scores(bundle,x)
    refs={k:predict_head(head,x) for k,head in bundle["references"].items()}
    watch=monitor(p) and not x["graduated_60s"]
    return dict(**p,watch=bool(watch),**{"ref_"+k:v for k,v in refs.items()})


if __name__=="__main__":
    freeze()
