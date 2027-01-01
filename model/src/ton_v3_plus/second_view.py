from tonml.core import digest, read, require

from . import second as s
from . import signal

PORT = "5ebe4a09ae39246367d1f578f0b56dff5de412a8b7a3771c7ca6eb1c92c97dd7"
PLAN = "e5916a3e4bb92b755284d2fbecf8fa4c5e22ed52462a7200b0ccee1b4a9270a4"


def verify():
    port = read(s.T / "portable.json", PORT)
    plan = read(s.T / "future_plan.json", PLAN)
    require(
        port["code"] == plan["predict"] == digest(s.__file__)
        and plan["signal"] == digest(signal.__file__)
        and port["fit"] == plan["fit"] == s.FIT
        and port["max_score_difference"] < 1e-12,
        "Second-look implementation changed",
    )
    return port
