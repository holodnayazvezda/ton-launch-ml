"""Portable JSON inference. No deserialization of executable model objects."""
from __future__ import annotations

from hashlib import sha256
from math import exp, isfinite, log, log1p
import json
from pathlib import Path
import re

from .core import HOME, OBSERVE, TON, require, read, encode, digest, iso
from .features import Trade, prefix_features

P_MIN=1e-8
ADDRESS=re.compile(r"0:[0-9A-Fa-f]{64}")


def logistic(x):
    return 1/(1+exp(-max(-60,min(60,x))))


def logit(p):
    p=max(P_MIN,min(1-P_MIN,p))
    return log(p)-log1p(-p)


def compress(v):
    return log1p(v) if v>=0 else -log1p(-v)


def evaluate(estimator,x):
    kind=estimator["kind"]
    if kind=="constant":
        return estimator["p"]
    if kind=="mix":
        return sum(weight*evaluate(component,x) for weight,component in estimator["components"])
    values=[float(x[key]) for key in estimator["columns"]]
    require(all(isfinite(v) for v in values),"Non-finite model input")
    raw=estimator["intercept"]
    if kind=="logit":
        for val,center,scale,w in zip(values,estimator["center"],estimator["scale"],estimator["weights"],strict=True):
            raw+=max(-8.,min(8.,(compress(val)-center)/scale))*w
    elif kind=="hist":
        for tree in estimator["trees"]:
            i=0
            while len(tree[i])>1:
                f,cut,left,right=tree[i]
                i=left if values[f]<=cut else right
            raw+=tree[i][0]
    else:
        raise ValueError(f"Unknown estimator {kind}")
    return logistic(raw)


def apply_calibration(p,cal):
    return logistic(cal["slope"]*logit(p)+cal["intercept"])


def predict_head(head,x):
    raw=evaluate(head["estimator"],x)
    p=apply_calibration(raw,head["calibration"])
    extra=head.get("context")
    if extra:
        adjustment=0.
        for key,mu,sd,w in zip(extra["columns"],extra["center"],extra["scale"],extra["weights"],strict=True):
            require(isfinite(x[key]),"Non-finite context")
            adjustment+=max(-4.,min(4.,(compress(x[key])-mu)/sd))*w
        p=logistic(head["calibration"]["intercept"]+head["calibration"]["slope"]*logit(raw)+adjustment)
    return p


def scores(bundle,x):
    """Output probabilities refer only to the explicitly defined curve events."""
    heads=bundle["heads"]
    support=predict_head(heads["both"],x)
    joint=predict_head(heads["rise20"],x)
    if heads["rise20"].get("conditional"):
        joint*=support
    else:
        joint=min(joint,support)
    result={"p_rise20":joint,"p_both":support}
    for key in ("fall20","peak2x","vwap_up20"):
        if key in heads:
            v=predict_head(heads[key],x)
            if key=="fall20":
                result["p_fall20_given_both"]=v
            else:
                result["p_"+key]=v*support
    return result


def monitor(probabilities):
    """Preregistered watchlist, never an instruction to submit a transaction."""
    return (probabilities["p_rise20"]>=.10 and probabilities["p_both"]>=.45
            and probabilities["p_fall20_given_both"]<=.30)
