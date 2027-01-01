"""Reusable offline entry point. Keep closed curves in the cohort without scoring."""

from __future__ import annotations

from ton_v2 import market, reader, release
from tonml.core import require

from . import cash, runtime

core = release.core


def unavailable(model, view):
    """Only a verified, already closed curve with zero eligible stakes can abstain here."""
    px, records = view["prefix"], view["records"]
    t0 = px["launch"]["activation_utc"]
    require(
        px["through_utc_exclusive"] == t0 + 15
        and any(
            e["graduated"] and t0 <= e["event_utc"] < t0 + 15 for e in px["events"]
        ),
        "Graduation not observed in the prefix",
    )
    chain = core.resilient.hashed([[r["lt"], r["hash"]] for r in records])
    state, risk, _ = model._model
    levels, panel = core.shared(px, state, risk, chain, view["flags"], records)
    require(
        set(panel) == set(market.KEYS)
        and all(r["status"] == "unavailable" for r in panel.values())
        and levels["chain_sha256"] == chain
        and levels["token_sha256"] == market.token(px["launch"]["account"])
        and levels["prefix_sha256"] == core.resilient.hashed(px)
        and levels["t0"] == t0,
        "Unverified closure",
    )
    return {
        "t0": t0,
        "token_sha256": levels["token_sha256"],
        "prefix_sha256": levels["prefix_sha256"],
        "chain_sha256": chain,
        "levels_sha256": core.resilient.hashed(levels),
        "files_sha256": view["files_sha256"],
        "matched_expected_sha256": view["matched_expected_sha256"],
        "transactions": len(records),
        "trades": len(px["events"]),
        "first_buyers": levels["first_buyers"],
        "profiles": None,
    }


class Predictor(runtime.Predictor):
    def __init__(self, *, preload=False, profit=False):
        super().__init__(preload=preload)
        self._cash = cash.load() if profit else None

    def _finish(self, rows, views, source):
        reply = super()._finish(rows, views, source)
        if self._cash is not None and reply["profiles"] is not None:
            reply["profit_diagnostic"] = cash.project(self._cash, reply)
        return reply

    def _checked(self, view):
        try:
            return core._score(self._model, view)
        except ValueError as exc:
            if str(exc) != "Unsupported fill":
                raise
            # This exception occurs in the delayed fill simulator on a completed
            # curve. The identity and first-15s clock were checked by _score.
            return unavailable(self, view)

    def __call__(self, readings):
        core.local._need(
            type(readings) in (tuple, list)
            and 1 <= len(readings) <= 3
            and all(
                type(pair) in (tuple, list) and len(pair) in (2, 3) for pair in readings
            ),
            "Нужно от одного до трёх чтений одного запуска",
        )
        if self._adapter is None:
            self._adapter = core.adapter()
        try:
            first = core.parse_pair(self._adapter, *readings[0])
            # Re-read and hash each supplied file. Share computation only across
            # *byte-identical* pairs inside this call, including closed curves.
            seen = {reader._key(first): first}
            views = [
                first,
                *(reader._repeat(self._adapter, seen, *r) for r in readings[1:]),
            ]
            checked = {key: self._checked(view) for key, view in seen.items()}
            rows = [
                {
                    **checked[reader._key(v)],
                    "matched_expected_sha256": v["matched_expected_sha256"],
                }
                for v in views
            ]
            if all(row["profiles"] is None for row in rows):
                record = core.combine(rows, release.rt.MODEL, source="local_files")
                if record["status"] != "conflict":
                    return self._closed(record)
            return self._finish(rows, views, "local_files")
        except core.Reject:
            raise
        except Exception:  # noqa: BLE001 - malformed pages cannot disclose their contents
            raise core.Reject("Вход или вычисление не прошли проверку") from None

    def _closed(self, record):
        record["status"] = "closed"
        for name, stamp, issued in (
            ("v2", release.BUNDLE, self.issued_ns),
            ("v3", self.v3_hash, self.v3_config["issued_ns"]),
        ):
            record[name] = {
                "sha256": stamp,
                "issued_ns": issued,
                "weights_precede_launch": record["t0"] * core.NS >= issued,
                "by_nanoton": dict.fromkeys(market.KEYS),
                "policy": {
                    "state": "abstain",
                    "stake_nanoton": None,
                    "reason": "graduated_in_prefix",
                },
                "execution_allowed": False,
                "trading_signal": False,
                "live_validated": False,
            }
        return record


class Session(runtime.Session):
    def __init__(self, *, profit=False):
        self._model = Predictor(preload=True, profit=profit)


def load(*, profit=False):
    return Session(profit=profit)
