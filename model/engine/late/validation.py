from model.engine.common.artifacts import digest, read, require
from model.engine.late import activity as signal
from model.engine.late import eligibility

PORT = "74b9b63e264cc7009daffd6e7f6b3aa465a89b64d1a3df79dd4ac8b32bf64654"
PLAN = "9f024c0d84fb5d960485117a1348d37200654a5a2d05a9abd86312574306c7bb"


def verify():
    port = read(eligibility.T / "portable.json", PORT)
    plan = read(eligibility.T / "future_plan.json", PLAN)
    require(
        port["code"] == plan["predict"] == digest(eligibility.__file__)
        and plan["signal"] == digest(signal.__file__)
        and port["fit"] == plan["fit"] == eligibility.FIT
        and port["max_score_difference"] < 1e-12,
        "Second-look implementation changed",
    )
    return port
