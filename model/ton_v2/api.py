"""Public, reusable, time-budgeted local inference API. No network code."""

from __future__ import annotations

from pathlib import Path

import ton_final_batch as batch

from . import journal, release

Reject = release.Reject


class Session:
    """One session per worker. Load the decoder once before attempting to score."""

    def __init__(self):
        self._predict = release.load(preload=True)

    def __call__(self, readings):
        return journal.timed(self._predict, readings)

    def one(self, factory, prefix, expected=None):
        return self([(factory, prefix, expected)])

    def stream(self, source, root=None):
        for row in batch.stream(self, source, root if root is not None else Path.cwd()):
            yield journal.message(row)

    def check(self):
        return self._predict.check(raw=True)


def load():
    return Session()
