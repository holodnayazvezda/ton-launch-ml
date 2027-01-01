"""Read verified collector archives and send only the requested prefix to the model."""

from __future__ import annotations

import json
from pathlib import Path

from model.engine.common.artifacts import require
from model.engine.pricing.execution import token

from .session import Session
from .types import CLOCKS, Age, Forecast


def _window(master_plan, master_db, account, factory_plan, factory_db, age):
    """Check page continuity to the end, but keep only the visible rows and the deployment."""
    from collector.core.store import scan_account
    from model.engine.chain.factory import FACTORY
    from model.engine.chain.feed import MAX_BODY
    from model.engine.chain.transactions import LIMIT

    activation = None
    chunks = []
    size = 0

    def retain(tx):
        nonlocal size, activation
        if activation is None:
            activation = tx
        if tx["now"] >= activation["now"] + age:
            return
        raw = json.dumps(tx, separators=(",", ":"), allow_nan=False).encode()
        size += len(raw) + 1
        require(
            len(chunks) + 1 < LIMIT and size + 20 <= MAX_BODY,
            "Окно превышает размер входа.",
        )
        chunks.append(raw)

    job, source = scan_account(master_plan, master_db, account, retain)
    require(activation is not None, "Нет активации в архиве токена.")
    start = activation["now"]
    end = start + age
    require(job.end >= end, "Окно сбора не покрывает нужный возраст токена.")
    message = activation["in_msg"]["hash"]
    require(type(message) is str and message, "Неизвестно сообщение активации.")
    deployments = []

    def match(tx):
        if tx["now"] > start or tx["now"] <= start - 60:
            return
        if any(
            m.get("hash") == message and m.get("destination") == account
            for m in tx["out_msgs"]
        ):
            require(not deployments, "Повтор сообщения Factory.")
            deployments.append(tx)

    _, factory_source = scan_account(factory_plan, factory_db, FACTORY, match)
    require(source == factory_source, "Нельзя смешивать пример и сетевые результаты.")
    require(len(deployments) == 1, "Не найдено развёртывание токена в архиве Factory.")
    factory = json.dumps(
        {"transactions": deployments}, separators=(",", ":"), allow_nan=False
    ).encode()
    master = b'{"transactions":[' + b",".join(chunks) + b"]}"
    return factory, master, end


def forecast_archive(
    db: Path,
    account: str,
    *,
    age: Age | None = None,
    config: Path | None = None,
    factory_db: Path | None = None,
    factory_config: Path | None = None,
    session: Session | None = None,
) -> Forecast:
    """Verify one historical prefix. A longer collection cannot extend the observation."""
    from collector.core.plan import DEFAULT_CONFIG, address, load

    if factory_config and not factory_db:
        raise ValueError("A separate Factory plan requires a Factory database.")
    if age is not None and (type(age) is not int or age not in CLOCKS):
        raise ValueError("age must be 1, 15 or 80")
    master_plan = load(config or DEFAULT_CONFIG)
    factory_plan = load(factory_config) if factory_config else master_plan
    address_raw = address(account)
    factory, master, end = _window(
        master_plan, db, address_raw, factory_plan, factory_db or db, age or 15
    )
    engine = session if session is not None else Session()
    return engine.forecast(
        factory,
        master,
        age=age,
        covered_until_utc_exclusive=end,
        expected_token_sha256=token(address_raw),
    )
