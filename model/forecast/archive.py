"""Adapter from the collector's verified SQLite pages to an inference session."""

from __future__ import annotations

from pathlib import Path

from .session import Session
from .types import Age, Forecast


def forecast_archive(
    db: Path,
    account: str,
    *,
    age: Age = 15,
    config: Path | None = None,
    factory_db: Path | None = None,
    factory_config: Path | None = None,
    session: Session | None = None,
) -> Forecast:
    """Read one closed window. The standard example does not need the collector."""
    from collector.core import store
    from collector.core.plan import DEFAULT_CONFIG, address, load
    from model.engine.chain.factory import FACTORY
    from model.engine.pricing.execution import token

    if factory_config and not factory_db:
        raise ValueError("A separate Factory plan requires a Factory database.")
    master_plan = load(config or DEFAULT_CONFIG)
    factory_plan = load(factory_config) if factory_config else master_plan
    factory = store.read_page(factory_plan, factory_db or db, FACTORY)
    master = store.read_page(master_plan, db, address(account))
    store.check_forecast_window(factory, master, age)
    engine = session if session is not None else Session()
    return engine.forecast(
        factory.raw,
        master.raw,
        age=age,
        covered_until_utc_exclusive=master.job.end,
        expected_pages=(factory.checksum, master.checksum),
        expected_token_sha256=token(master.job.account),
    )
