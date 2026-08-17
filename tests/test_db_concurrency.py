"""Concurrency/isolation tests for the production database engine.

These tests document the intended behavior after the ``StaticPool`` audit:

* The application's file-based SQLite engine must NOT use ``StaticPool``
  (a single shared connection). With ``StaticPool``, concurrent requests share
  one SQLite transaction, so one request's ``commit``/``rollback`` silently
  affects another request's writes (transaction bleed / lost data).
* The default ``QueuePool`` gives each concurrent request its own connection,
  so transactions stay isolated.

The tests build a throwaway file database using the exact engine arguments
from ``app/database.py`` (post-audit). They never touch ``data/research.db``.
"""

from __future__ import annotations

import asyncio
import pathlib
import tempfile

import pytest
from sqlalchemy import Column, Integer, String, select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import declarative_base
from sqlalchemy.pool import StaticPool

from app import database as app_database

Base = declarative_base()


class _Item(Base):
    __tablename__ = "concurrency_items"
    id = Column(Integer, primary_key=True)
    name = Column(String, default="x")


def _make_engine():
    """A temp-file engine configured exactly like ``app/database.py``."""
    tmp = tempfile.mkdtemp()
    url = "sqlite+aiosqlite:///" + str(
        pathlib.Path(tmp) / "concurrency.db"
    )
    return create_async_engine(
        url,
        connect_args={"check_same_thread": False},
        echo=False,
    )


@pytest.fixture
async def concurrency_engine():
    engine = _make_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
def session_factory(concurrency_engine):
    return async_sessionmaker(
        bind=concurrency_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


def test_production_engine_does_not_use_static_pool():
    """Regression guard: the production file engine must keep per-connection
    transactions, not a single shared ``StaticPool`` connection."""
    pool = app_database.engine.sync_engine.pool
    assert not isinstance(pool, StaticPool)
    assert "QueuePool" in type(pool).__name__


def test_production_engine_is_sqlite_file():
    assert app_database.APP_SETTINGS.database_url.startswith("sqlite+aiosqlite:///")


async def test_concurrent_reads_are_safe(session_factory):
    async with session_factory() as db:
        db.add_all([_Item(name=f"r-{i}") for i in range(20)])
        await db.commit()

    async def reader() -> int:
        count = 0
        for _ in range(5):
            async with session_factory() as db:
                rows = (await db.execute(select(_Item))).scalars().all()
                count += len(rows)
        return count

    totals = await asyncio.gather(*[reader() for _ in range(10)])
    assert sum(totals) == 10 * 5 * 20


async def test_overlapping_rollback_does_not_erase_other_writes(session_factory):
    """Regression test for the StaticPool transaction-bleed bug.

    Before the fix, two concurrent sessions shared one connection. When
    session A flushed a write and later rolled back while session B committed,
    B's committed write was silently rolled back too (B was told success but
    its data was lost).
    """
    async with session_factory() as db:
        db.add(_Item(name="original"))
        await db.commit()

    async def writer_a() -> str:
        async with session_factory() as db:
            row = (await db.execute(select(_Item).limit(1))).scalar_one()
            row.name = "will-rollback"
            await db.flush()
            await asyncio.sleep(0.2)
            await db.rollback()
            return "A rolled back"

    async def writer_b() -> str:
        await asyncio.sleep(0.05)
        async with session_factory() as db:
            row = (await db.execute(select(_Item).limit(1))).scalar_one()
            row.name = "committed-by-B"
            await db.commit()
            return "B committed"

    results = await asyncio.gather(writer_a(), writer_b())
    assert "A rolled back" in results
    assert "B committed" in results

    async with session_factory() as db:
        rows = (await db.execute(select(_Item))).scalars().all()
    assert [(r.name) for r in rows] == ["committed-by-B"]


async def test_overlapping_commits_preserve_both_inserts(session_factory):
    """Two concurrent insert+commit requests must both persist their rows."""
    async with session_factory() as db:
        db.add(_Item(name="seed"))
        await db.commit()

    async def insert(name: str, delay: float) -> str:
        async with session_factory() as db:
            db.add(_Item(name=name))
            await db.flush()
            await asyncio.sleep(delay)
            await db.commit()
            return "ok"

    results = await asyncio.gather(insert("trial-a", 0.2), insert("trial-b", 0.05))
    assert results == ["ok", "ok"]

    async with session_factory() as db:
        names = (await db.execute(select(_Item.name))).scalars().all()
    assert sorted(names) == ["seed", "trial-a", "trial-b"]