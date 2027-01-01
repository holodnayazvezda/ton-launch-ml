"""One local TON Center client at a time for the optional observation CLIs."""

import math
import os
import time
from contextlib import contextmanager

from .core import DATA, require


@contextmanager
def exclusive_reader():
    import fcntl

    folder = DATA / "ton_ml_latency"
    folder.mkdir(exist_ok=True, parents=True)
    fd = os.open(folder / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise ValueError("A local TON Center collection is already running") from e
        deadline = float(lock.read(64) or b"0")
        require(math.isfinite(deadline) and 0 <= deadline <= time.time() + 30, "Invalid read clock")
        if deadline > time.time():
            time.sleep(max(0, deadline - time.time()))
        try:
            yield
        finally:
            lock.seek(0)
            lock.write(f"{time.time() + 1.35:.6f}\n".encode())
            lock.truncate()
            lock.flush()
