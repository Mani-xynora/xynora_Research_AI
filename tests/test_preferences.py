from __future__ import annotations

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.db_models import UserPreference


@pytest.mark.asyncio
async def test_list_preferences_empty(authenticated_client: AsyncClient) -> None:
    """
    Test listing all preferences.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    response = await authenticated_client.get("/api/preferences")
    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.asyncio
async def test_create_preference(authenticated_client: AsyncClient) -> None:
    """
    Test creating a preference.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    response = await authenticated_client.put(
        "/api/preferences/theme",
        json={"value": "dark"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["key"] == "theme"
    assert data["value"] == "dark"


@pytest.mark.asyncio
async def test_update_preference(authenticated_client: AsyncClient) -> None:
    """
    Test updating a preference.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    await authenticated_client.put("/api/preferences/lang", json={"value": "en"})
    response = await authenticated_client.put("/api/preferences/lang", json={"value": "fr"})
    assert response.status_code == 200
    assert response.json()["value"] == "fr"


@pytest.mark.asyncio
async def test_get_preference(authenticated_client: AsyncClient) -> None:
    """
    Test retrieving a specific preference.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    await authenticated_client.put("/api/preferences/timezone", json={"value": "UTC"})
    response = await authenticated_client.get("/api/preferences/timezone")
    assert response.status_code == 200
    assert response.json()["value"] == "UTC"


@pytest.mark.asyncio
async def test_get_preference_not_found(authenticated_client: AsyncClient) -> None:
    """
    Test retrieving non-existent preference.

    The endpoint requires authentication, so the authenticated client is
    used to exercise the endpoint's own 404 behavior.
    """
    response = await authenticated_client.get("/api/preferences/nonexistent")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_delete_preference(authenticated_client: AsyncClient) -> None:
    """
    Test deleting a preference.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    await authenticated_client.put("/api/preferences/temp", json={"value": "temp_value"})
    response = await authenticated_client.delete("/api/preferences/temp")
    assert response.status_code == 204

    get_resp = await authenticated_client.get("/api/preferences/temp")
    assert get_resp.status_code == 404


@pytest.mark.asyncio
async def test_list_preferences(authenticated_client: AsyncClient) -> None:
    """
    Test listing multiple preferences.
    Uses authenticated_client fixture to bypass authentication checks.
    """
    await authenticated_client.put("/api/preferences/a", json={"value": "1"})
    await authenticated_client.put("/api/preferences/b", json={"value": "2"})
    response = await authenticated_client.get("/api/preferences")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 2


# ── Persistence verification ─────────────────────────────────────────────
# These tests prove that a preference created/updated through the API is
# actually committed to the database, by re-reading the row through a
# SEPARATE session bound to the same test engine. They do not rely on the
# request session's identity map, so they would fail if the endpoint ever
# skipped db.commit() on the create path.


def _new_session(async_engine) -> AsyncSession:
    return async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )()


async def _load_preference(async_engine, key: str) -> UserPreference | None:
    async with _new_session(async_engine) as session:
        result = await session.execute(
            select(UserPreference).where(UserPreference.key == key)
        )
        return result.scalar_one_or_none()


@pytest.mark.asyncio
async def test_create_preference_persisted_to_db(
    authenticated_client: AsyncClient,
    async_engine,
) -> None:
    """PUT of a new preference is committed and visible in a fresh session."""
    key = f"persist-create-{__import__('uuid').uuid4().hex}"
    response = await authenticated_client.put(
        f"/api/preferences/{key}", json={"value": "dark"}
    )
    assert response.status_code == 200
    assert response.json()["value"] == "dark"

    pref = await _load_preference(async_engine, key)
    assert pref is not None, "New preference was not persisted"
    assert pref.value == "dark"


@pytest.mark.asyncio
async def test_update_preference_persisted_to_db(
    authenticated_client: AsyncClient,
    async_engine,
) -> None:
    """PUT on an existing preference commits the new value."""
    key = f"persist-update-{__import__('uuid').uuid4().hex}"
    await authenticated_client.put(f"/api/preferences/{key}", json={"value": "en"})
    response = await authenticated_client.put(
        f"/api/preferences/{key}", json={"value": "fr"}
    )
    assert response.status_code == 200
    assert response.json()["value"] == "fr"

    pref = await _load_preference(async_engine, key)
    assert pref is not None, "Preference row disappeared"
    assert pref.value == "fr", "Updated value was not persisted"


@pytest.mark.asyncio
async def test_read_after_write_matches_put(
    authenticated_client: AsyncClient,
) -> None:
    """GET returns the exact value just written by PUT."""
    key = f"persist-read-{__import__('uuid').uuid4().hex}"
    put_resp = await authenticated_client.put(
        f"/api/preferences/{key}", json={"value": "UTC"}
    )
    assert put_resp.status_code == 200

    get_resp = await authenticated_client.get(f"/api/preferences/{key}")
    assert get_resp.status_code == 200
    assert get_resp.json()["value"] == "UTC"
