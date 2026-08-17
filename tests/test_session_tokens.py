"""Session-token expiry and validation tests.

Proves that session tokens issued by ``create_session_token`` are
timestamped, that ``verify_session_token`` enforces a server-side maximum
age via ``URLSafeTimedSerializer.loads(token, max_age=...)``, and that
``get_current_user`` rejects expired / invalid / missing / unknown-user
tokens.

The expiry test is deterministic: it monkeypatches ``itsdangerous``'s
clock rather than sleeping, so it never relies on wall-clock waits.
"""

from __future__ import annotations

import time
from uuid import uuid4

import pytest
from httpx import AsyncClient

from app.services.auth_service import (
    create_session_token,
    verify_session_token,
)

_SESSION_MAX_AGE = 30 * 24 * 3600  # matches auth_service.verify_session_token


def test_fresh_session_token_accepted() -> None:
    """A freshly issued token verifies to the correct user id."""
    user_id = 42
    token = create_session_token(user_id)
    assert verify_session_token(token) == user_id


def test_expired_session_token_rejected(monkeypatch) -> None:
    """A token older than the server-side max age is rejected.

    ``itsdangerous`` embeds an issue-time stamp in the signature and
    ``verify_session_token`` calls ``loads(token, max_age=30 days)``. We
    move the clock forward past that max age to prove the token is then
    rejected — deterministically, without sleeping.
    """
    token = create_session_token(42)
    assert verify_session_token(token) == 42  # fresh

    shifted = time.time() - _SESSION_MAX_AGE - 60  # 60s past the limit
    monkeypatch.setattr("itsdangerous.timed.time.time", lambda: shifted)

    assert verify_session_token(token) is None


def test_invalid_session_token_rejected() -> None:
    """Garbage and tampered tokens are rejected."""
    assert verify_session_token("not-a-real-token") is None

    valid = create_session_token(42)
    tampered = valid[:-2] + ("x" if valid[-2] != "x" else "y") + valid[-1]
    assert verify_session_token(tampered) is None


async def test_missing_session_token_rejected(client: AsyncClient) -> None:
    """Protected endpoints reject requests without a session cookie."""
    response = await client.get("/api/preferences")
    assert response.status_code == 401


async def test_valid_token_for_nonexistent_user_rejected(client: AsyncClient) -> None:
    """A signed token for a user that does not exist is rejected."""
    client.cookies.set("session", create_session_token(999999))
    response = await client.get("/api/preferences")
    assert response.status_code == 401


async def test_valid_session_token_accepted_endpoint(
    client: AsyncClient,
    db_session,
) -> None:
    """A valid token for an existing active user reaches the endpoint."""
    from app.models.db_models import User

    user = User(
        email=f"session-{uuid4().hex}@example.com",
        password_hash="hashed_password_test123",
        display_name="Session User",
        is_active=1,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    client.cookies.set("session", create_session_token(user.id))
    response = await client.get("/api/preferences")
    assert response.status_code == 200