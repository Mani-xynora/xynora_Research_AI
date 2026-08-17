"""CSRF audit tests.

Documents the existing CSRF mitigations for the cookie-session architecture.

The application authenticates exclusively via an HttpOnly session cookie set
with ``SameSite=Lax``. Browsers do not attach SameSite=Lax cookies to any
cross-site POST/PUT/DELETE request (form, fetch, or XHR). Additionally, nearly
every state-changing endpoint requires an ``application/json`` body, which a
cross-site HTML form cannot produce.

These tests prove, deterministically and without a real browser, that:

* a cookie-less request (what a cross-site browser sends under SameSite=Lax)
  is rejected with 401 on every authenticated state-changing endpoint, and
* even with a valid session cookie attached, a form-encoded body (the only
  body an HTML form can send) is rejected with 422 on JSON-only endpoints.

The legitimate same-origin flow (cookie + JSON body) and safe GET requests are
verified to be unaffected.
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from httpx import AsyncClient

from app.services.auth_service import create_session_token


async def _make_authed_client(client: AsyncClient, db_session) -> AsyncClient:
    from app.models.db_models import User

    user = User(
        email=f"csrf-{uuid4().hex}@example.com",
        password_hash="hashed_password_test123",
        display_name="CSRF Test User",
        is_active=1,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    client.cookies.set("session", create_session_token(user.id))
    return client


CROSS_SITE_CANDIDATES = [
    pytest.param("PUT", "/api/preferences/theme", {"json": {"value": "dark"}}, id="put-preference"),
    pytest.param("DELETE", "/api/preferences/theme", {}, id="delete-preference"),
    pytest.param("PUT", "/api/documents/1", {"json": {"original_name": "x"}}, id="put-document"),
    pytest.param("DELETE", "/api/documents/1", {}, id="delete-document"),
    pytest.param("POST", "/api/chat", {"json": {"message": "hi", "history": []}}, id="post-chat"),
    pytest.param(
        "POST", "/api/reports/generate", {"json": {"query": "q"}}, id="post-report-generate"
    ),
    pytest.param(
        "POST",
        "/api/reports/async-generate",
        {"json": {"query": "q", "report_style": "executive"}},
        id="post-report-async",
    ),
    pytest.param("DELETE", "/api/reports/1", {}, id="delete-report"),
    pytest.param(
        "POST",
        "/api/auth/change-password",
        {"json": {"current_password": "old", "new_password": "new"}},
        id="change-password",
    ),
]


@pytest.mark.parametrize("method,url,kwargs", CROSS_SITE_CANDIDATES)
async def test_state_changing_endpoints_reject_cookieless_requests(
    client: AsyncClient,
    method: str,
    url: str,
    kwargs: dict,
) -> None:
    """A cross-site browser under SameSite=Lax sends no session cookie.

    Every authenticated state-changing endpoint must therefore reject the
    request with 401 before any server-side state change can occur.
    """
    response = await client.request(method, url, **kwargs)
    assert response.status_code == 401


async def test_document_upload_rejects_cookieless_request(client: AsyncClient) -> None:
    """The multipart upload endpoint is also cookie-gated.

    Unlike the JSON endpoints it is form-submittable, so SameSite=Lax is the
    deciding control here: without the session cookie it is rejected (401).
    """
    response = await client.post(
        "/api/documents/upload",
        files={"file": ("x.pdf", b"%PDF-1.4 test", "application/pdf")},
    )
    assert response.status_code == 401


async def test_json_endpoints_reject_form_encoded_body(client: AsyncClient, db_session) -> None:
    """Second layer: JSON-only endpoints reject HTML-form bodies.

    Even with a valid session cookie attached, a cross-site HTML form can only
    send urlencoded/multipart/text-plain content — never application/json — so
    the body is rejected with 422 before any state change.
    """
    await _make_authed_client(client, db_session)
    response = await client.put("/api/preferences/theme", data={"value": "dark"})
    assert response.status_code == 422


async def test_same_origin_state_changing_request_succeeds(client: AsyncClient, db_session) -> None:
    """The legitimate same-origin flow (cookie + JSON body) is not blocked."""
    await _make_authed_client(client, db_session)
    response = await client.put("/api/preferences/theme", json={"value": "dark"})
    assert response.status_code == 200
    assert response.json()["value"] == "dark"
    # Clean up so the shared test database stays empty for other tests.
    cleanup = await client.delete("/api/preferences/theme")
    assert cleanup.status_code == 204


async def test_safe_get_requests_not_blocked(client: AsyncClient, db_session) -> None:
    """Safe GET requests are unaffected, public and authenticated."""
    health = await client.get("/health")
    assert health.status_code == 200

    await _make_authed_client(client, db_session)
    prefs = await client.get("/api/preferences")
    assert prefs.status_code == 200


async def test_logout_is_public_by_design(client: AsyncClient) -> None:
    """Documents that logout requires no session (public by design).

    Logout is a nuisance-level cross-site concern only (no server data is
    changed) and is out of scope for the authenticated state-changing endpoint
    finding; recorded as a residual observation in the audit report.
    """
    response = await client.post("/api/auth/logout")
    assert response.status_code == 200
    assert response.json().get("success") is True