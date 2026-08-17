from __future__ import annotations

import hashlib
import os
from typing import Any, AsyncGenerator
from uuid import uuid4

import pytest
from fastapi import Depends, Request
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

# The test environment must be able to load application settings, which
# requires PASSWORD_RESET_SECRET. Provide a test-only default when the
# developer has not set one; ``setdefault`` never overrides a real value.
# The security tests in test_auth_security.py explicitly verify that a
# missing / placeholder secret still raises, so this does not weaken them.
os.environ.setdefault("PASSWORD_RESET_SECRET", "test-only-secret-for-pytest")

from app.database import get_db
from app.logging_config import configure_logging
from app.models.db_models import Base
from app.routers.auth import get_current_user

configure_logging(level=1000)

TEST_DB_URL = "sqlite+aiosqlite://"


@pytest.fixture(scope="session")
async def async_engine():
    engine = create_async_engine(
        TEST_DB_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=False,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
async def db_session(async_engine) -> AsyncGenerator[AsyncSession, None]:
    session_factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    session = session_factory()
    try:
        yield session
    finally:
        await session.close()


@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """
    Create a test client with database mocked.

    This fixture overrides the get_db dependency but does NOT mock authentication.
    Tests that need authentication should use the authenticated_client fixture.
    """
    from app.main import app

    async def _get_db_override() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    app.dependency_overrides[get_db] = _get_db_override

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    return b"%PDF-1.4 sample content\nThis is a test document.\n"


@pytest.fixture
def sample_docx_bytes() -> bytes:
    return b"PK\x03\x04 sample docx content"


@pytest.fixture
def sample_markdown() -> str:
    return """# Test Report

## Introduction
This is a test report.

## Key Findings
- Finding one
- Finding two

## Conclusion
Test conclusion.
"""


# ── Authentication Test Fixtures ─────────────────────────────────────────

def _create_test_user(db_session: AsyncSession, display_name: str = "Test User") -> Any:
    """Insert a unique active ``User`` row into the test database."""
    from app.models.db_models import User

    user = User(
        email=f"test-{uuid4().hex}@example.com",
        password_hash="hashed_password_test123",
        display_name=display_name,
        is_active=1,
    )
    db_session.add(user)
    return user


def _mock_current_user(user: Any) -> Any:
    """Build a ``get_current_user`` override that returns ``user``.

    The signature mirrors the production dependency
    (``app/routers/auth.py::get_current_user``) so FastAPI resolves the
    ``db`` sub-dependency exactly as it does in production.
    """

    async def _override(
        request: Request,
        db: AsyncSession = Depends(get_db),
    ) -> Any:
        return user

    return _override


@pytest.fixture
async def test_user(db_session: AsyncSession) -> Any:
    """Create a unique active test user for authenticated API tests."""
    user = _create_test_user(db_session)
    await db_session.commit()
    await db_session.refresh(user)
    return user


@pytest.fixture
async def authenticated_client(
    db_session: AsyncSession,
) -> AsyncGenerator[AsyncClient, None]:
    """
    Create an authenticated test client.

    This fixture creates a real test user in the test database and
    overrides the ``get_current_user`` dependency so that authenticated
    endpoints run against that user. The ``get_db`` dependency is also
    overridden so endpoint handlers use the same test database session.

    The overrides are scoped to the fixture lifetime and are restored on
    teardown, so one test's authentication state never leaks into another.
    """
    from app.main import app

    user = _create_test_user(db_session)
    await db_session.commit()
    await db_session.refresh(user)

    async def _get_db_override() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    original_get_db = app.dependency_overrides.get(get_db)
    original_get_current_user = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_db] = _get_db_override
    app.dependency_overrides[get_current_user] = _mock_current_user(user)

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac
    finally:
        # Restore any pre-existing overrides; otherwise remove ours.
        if original_get_db is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = original_get_db
        if original_get_current_user is None:
            app.dependency_overrides.pop(get_current_user, None)
        else:
            app.dependency_overrides[get_current_user] = original_get_current_user


@pytest.fixture
async def authenticated_client_with_doc(
    db_session: AsyncSession,
    sample_pdf_bytes: bytes,
) -> AsyncGenerator[AsyncClient, None]:
    """
    Create an authenticated test client with a sample document.

    This fixture creates a test user, uploads a sample PDF document,
    and provides an authenticated client for testing document operations.
    """
    from app.main import app
    from app.services.document_service import DocumentService

    user = _create_test_user(db_session, display_name="Test Document User")
    await db_session.commit()
    await db_session.refresh(user)

    # Upload a sample document
    document_service = DocumentService()
    await document_service.process_upload(
        file=sample_pdf_bytes,
        filename="test.pdf",
        db=db_session,
    )

    async def _get_db_override() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    original_get_db = app.dependency_overrides.get(get_db)
    original_get_current_user = app.dependency_overrides.get(get_current_user)
    app.dependency_overrides[get_db] = _get_db_override
    app.dependency_overrides[get_current_user] = _mock_current_user(user)

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac
    finally:
        # Restore any pre-existing overrides; otherwise remove ours.
        if original_get_db is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = original_get_db
        if original_get_current_user is None:
            app.dependency_overrides.pop(get_current_user, None)
        else:
            app.dependency_overrides[get_current_user] = original_get_current_user
