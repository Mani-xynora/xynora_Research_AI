from __future__ import annotations

import logging
from pathlib import Path
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import APP_SETTINGS

logger = logging.getLogger(__name__)

_DB_PATH = Path(str(APP_SETTINGS.database_url).replace("sqlite+aiosqlite:///", ""))
_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# File-based SQLite. SQLAlchemy's default pool for a file DB is a QueuePool,
# which gives every concurrent request its own connection (and therefore its
# own transaction). A single shared StaticPool connection must NOT be used
# here: concurrent requests would share one SQLite transaction, so one
# request's commit/rollback can silently affect another request's writes.
engine = create_async_engine(
    APP_SETTINGS.database_url,
    connect_args={"check_same_thread": False},
    echo=False,
)

AsyncSessionLocal: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    db = AsyncSessionLocal()
    try:
        yield db
    finally:
        await db.close()


async def init_db() -> None:
    from app.models.db_models import Base

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database initialised at %s", _DB_PATH)
