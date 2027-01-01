from __future__ import annotations

import re
from math import log1p

ADDRESS = re.compile(r"0:[0-9A-Fa-f]{64}")


def compress(v):
    return log1p(v) if v >= 0 else -log1p(-v)
