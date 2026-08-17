"""Security tests for Google OAuth ID-token verification.

The production verifier (``app/routers/google_auth.py::_verify_google_id_token``)
relies on Google's official ``google-auth`` library
(``google.oauth2.id_token.verify_oauth2_token``), which fetches Google's
signing keys from Google's own certs/JWKS endpoint and validates signature,
issuer, audience and ``iat``/``exp``.

All network endpoints are mocked with a test-only RSA keypair; no real Google
API calls are made.
"""

from __future__ import annotations

import base64
import json
import pathlib
import time
from urllib.parse import parse_qs, urlsplit

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.auth import exceptions as google_auth_exceptions
from google.oauth2 import id_token as google_id_token
from httpx import ASGITransport, AsyncClient
from itsdangerous import TimestampSigner
from jwt.api_jwk import PyJWKSet
from jwt.jwks_client import PyJWKClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import SESSION_SECRET
from app.models.db_models import User
from app.routers import google_auth as google_auth_module

TEST_CLIENT_ID = "test-client-id-12345.apps.googleusercontent.com"
TEST_KID = "test-oauth-signing-key-1"


# ── Helpers ────────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def rsa_keypair() -> dict:
    """A test-only RSA keypair used to mint and verify tokens."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ).decode("utf-8")
    public_pem = key.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return {"private_pem": private_pem, "public_pem": public_pem}


def _base64url_int(value: int) -> str:
    length = (value.bit_length() + 7) // 8
    return base64.urlsafe_b64encode(value.to_bytes(length, "big")).rstrip(b"=").decode()


def _public_key_to_jwk(public_pem: str, kid: str = TEST_KID) -> dict:
    """Build a JWK dict (``kty``/``n``/``e``/``kid``) from an RSA public key PEM."""
    key = serialization.load_pem_public_key(public_pem.encode("utf-8"))
    numbers = key.public_numbers()
    return {
        "kty": "RSA",
        "kid": kid,
        "alg": "RS256",
        "use": "sig",
        "n": _base64url_int(numbers.n),
        "e": _base64url_int(numbers.e),
    }


def _make_id_token(
    private_pem: str,
    *,
    iss: str = "https://accounts.google.com",
    aud: str = TEST_CLIENT_ID,
    sub: str = "123456789012345678901",
    email: str = "google.user@example.com",
    email_verified: bool = True,
    name: str = "Google User",
    iat: int | None = None,
    exp: int | None = None,
    include_time: bool = True,
    kid: str = TEST_KID,
    alg: str = "RS256",
    **extra,
) -> str:
    now = int(time.time())
    payload: dict = {
        "iss": iss,
        "aud": aud,
        "sub": sub,
        "email": email,
        "email_verified": email_verified,
        "name": name,
    }
    if include_time:
        payload["iat"] = now - 60 if iat is None else iat
        payload["exp"] = now + 3600 if exp is None else exp
    elif iat is not None or exp is not None:
        if iat is not None:
            payload["iat"] = iat
        if exp is not None:
            payload["exp"] = exp
    payload.update(extra)
    return pyjwt.encode(payload, private_pem, algorithm=alg, headers={"kid": kid})


def _patch_certs_x509(monkeypatch, rsa_keypair, kid: str = TEST_KID) -> None:
    """Point google-auth's cert fetcher at a ``{kid: public_pem}`` map."""
    monkeypatch.setattr(
        google_id_token,
        "_fetch_certs",
        lambda request, certs_url: {kid: rsa_keypair["public_pem"]},
    )


def _patch_certs_jwks(monkeypatch, rsa_keypair) -> dict:
    """Point google-auth's cert fetcher at a JWKS document (``{"keys": [...]}``)."""
    jwk = _public_key_to_jwk(rsa_keypair["public_pem"])
    monkeypatch.setattr(
        google_id_token,
        "_fetch_certs",
        lambda request, certs_url: {"keys": [jwk]},
    )
    monkeypatch.setattr(
        PyJWKClient,
        "get_jwk_set",
        lambda self, refresh=False: PyJWKSet([jwk]),
    )
    return jwk


def _patch_client_id(monkeypatch) -> None:
    monkeypatch.setattr(google_auth_module, "GOOGLE_CLIENT_ID", TEST_CLIENT_ID)


def _other_private_pem() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ).decode("utf-8")


# ── Direct verifier tests: x509 cert path (Google's public key cert endpoint) ──


def test_valid_token_returns_verified_claims(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"])

    claims = google_auth_module._verify_google_id_token(token)

    assert claims["sub"] == "123456789012345678901"
    assert claims["email"] == "google.user@example.com"
    assert claims["email_verified"] is True
    assert claims["aud"] == TEST_CLIENT_ID


def test_wrong_signature_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    token = _make_id_token(_other_private_pem(), kid=TEST_KID)

    with pytest.raises(google_auth_exceptions.MalformedError):
        google_auth_module._verify_google_id_token(token)


def test_expired_token_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"], exp=int(time.time()) - 60)

    with pytest.raises(google_auth_exceptions.InvalidValue):
        google_auth_module._verify_google_id_token(token)


def test_future_issued_token_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"], iat=int(time.time()) + 3600)

    with pytest.raises(google_auth_exceptions.InvalidValue):
        google_auth_module._verify_google_id_token(token)


def test_wrong_audience_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"], aud="another-client-id")

    with pytest.raises(google_auth_exceptions.InvalidValue):
        google_auth_module._verify_google_id_token(token)


def test_wrong_issuer_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"], iss="https://evil.example.com")

    with pytest.raises(google_auth_exceptions.GoogleAuthError):
        google_auth_module._verify_google_id_token(token)


def test_malformed_token_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)

    with pytest.raises(Exception):
        google_auth_module._verify_google_id_token("this-is-not-a-jwt")


def test_missing_time_claims_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    now = int(time.time())
    token = _make_id_token(
        rsa_keypair["private_pem"],
        include_time=False,
        nbf=now - 60,
    )

    with pytest.raises(google_auth_exceptions.MalformedError):
        google_auth_module._verify_google_id_token(token)


def test_unknown_key_id_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"], kid="unknown-kid")

    with pytest.raises(google_auth_exceptions.MalformedError):
        google_auth_module._verify_google_id_token(token)


def test_unsupported_algorithm_rejected(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)
    now = int(time.time())
    token = pyjwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": TEST_CLIENT_ID,
            "sub": "123456789012345678901",
            "email": "google.user@example.com",
            "email_verified": True,
            "iat": now - 60,
            "exp": now + 3600,
        },
        b"test-hmac-secret",
        algorithm="HS256",
        headers={"kid": TEST_KID, "alg": "HS256"},
    )

    with pytest.raises(google_auth_exceptions.InvalidValue):
        google_auth_module._verify_google_id_token(token)


def test_cert_fetch_failure_propagates(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)

    def _raise(request, certs_url):
        raise google_auth_exceptions.TransportError("could not fetch Google certs")

    monkeypatch.setattr(google_id_token, "_fetch_certs", _raise)
    token = _make_id_token(rsa_keypair["private_pem"])

    with pytest.raises(google_auth_exceptions.TransportError):
        google_auth_module._verify_google_id_token(token)


# ── Direct verifier tests: JWKS path (Google's JWKS response format) ──


def test_jwks_path_accepts_valid_token(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_jwks(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"])

    claims = google_auth_module._verify_google_id_token(token)

    assert claims["sub"] == "123456789012345678901"


def test_jwks_path_rejects_wrong_signature(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_jwks(monkeypatch, rsa_keypair)
    token = _make_id_token(_other_private_pem(), kid=TEST_KID)

    with pytest.raises(pyjwt.exceptions.InvalidSignatureError):
        google_auth_module._verify_google_id_token(token)


def test_jwks_path_rejects_wrong_audience(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_jwks(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"], aud="other-client")

    with pytest.raises(pyjwt.exceptions.InvalidAudienceError):
        google_auth_module._verify_google_id_token(token)


def test_jwks_path_rejects_expired_token(monkeypatch, rsa_keypair):
    _patch_client_id(monkeypatch)
    _patch_certs_jwks(monkeypatch, rsa_keypair)
    token = _make_id_token(rsa_keypair["private_pem"], exp=int(time.time()) - 60)

    with pytest.raises(pyjwt.exceptions.ExpiredSignatureError):
        google_auth_module._verify_google_id_token(token)


# ── Callback endpoint tests ────────────────────────────────────────────────


@pytest.fixture
async def oauth_callback_client(async_engine, rsa_keypair, monkeypatch):
    """Drive ``/api/auth/google/callback`` with a stubbed authorization-code
    exchange and a mocked Google signing-key endpoint."""
    from app.main import app

    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)

    session_factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    monkeypatch.setattr(google_auth_module, "AsyncSessionLocal", session_factory)

    # The test engine is a shared in-memory StaticPool; start each callback
    # test from an empty users table so rejection tests can assert no row was
    # created by the callback itself.
    from sqlalchemy import delete

    async with session_factory() as db:
        await db.execute(delete(User))
        await db.commit()

    holder: dict = {"id_token": ""}

    async def _fake_token_exchange(request, **kwargs):
        return {"id_token": holder.get("id_token", "")}

    monkeypatch.setattr(
        google_auth_module.oauth.google,
        "authorize_access_token",
        _fake_token_exchange,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, holder


@pytest.fixture
async def oauth_state_client(async_engine, rsa_keypair, monkeypatch):
    """Drive ``/api/auth/google/login`` and ``/callback`` through Authlib's
    real session-based state machinery (Starlette SessionMiddleware storing and
    validating OAuth state in the signed ``oauth_session`` cookie), with only
    the network boundaries stubbed (provider metadata discovery and the token
    POST). The ID-token signing-key endpoint is mocked as in the other fixture.
    """
    from app.main import app

    _patch_client_id(monkeypatch)
    _patch_certs_x509(monkeypatch, rsa_keypair)

    session_factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    monkeypatch.setattr(google_auth_module, "AsyncSessionLocal", session_factory)

    from sqlalchemy import delete

    async with session_factory() as db:
        await db.execute(delete(User))
        await db.commit()

    async def _fake_metadata():
        return {
            "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
            "token_endpoint": "https://oauth2.googleapis.com/token",
        }

    monkeypatch.setattr(
        google_auth_module.oauth.google, "load_server_metadata", _fake_metadata
    )

    holder: dict = {"id_token": ""}

    async def _fake_fetch_access_token(**kwargs):
        return {"id_token": holder.get("id_token", "")}

    monkeypatch.setattr(
        google_auth_module.oauth.google, "fetch_access_token", _fake_fetch_access_token
    )

    async def _fake_parse_id_token(token, **kwargs):
        return {}

    monkeypatch.setattr(
        google_auth_module.oauth.google, "parse_id_token", _fake_parse_id_token
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, holder


def _cookie_value(set_cookie: str, name: str) -> str | None:
    """Extract a single cookie's value from a ``Set-Cookie`` header."""
    for part in set_cookie.split(";"):
        part = part.strip()
        if part.startswith(name + "="):
            return part[len(name) + 1 :]
    return None


def _session_cookie_payload(set_cookie: str, name: str) -> dict:
    """Decode a Starlette session cookie into its raw session dict."""
    value = _cookie_value(set_cookie, name)
    assert value is not None, f"no {name}= cookie in {set_cookie!r}"
    signer = TimestampSigner(SESSION_SECRET)
    data = signer.unsign(value.encode("utf-8"), max_age=300)
    return json.loads(base64.b64decode(data))


async def _login_state(client: AsyncClient) -> str:
    """Run the real login flow and return the ``state`` echoed in the
    authorization URL."""
    resp = await client.get("/api/auth/google/login")
    assert resp.status_code in (302, 307)
    location = resp.headers["location"]
    assert location.startswith("https://accounts.google.com/o/oauth2/v2/auth")
    query = parse_qs(urlsplit(location).query)
    return query["state"][0]


async def _callback(client: AsyncClient) -> None:
    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")
    assert resp.status_code in (302, 307)
    assert resp.headers["location"].endswith("/app")
    set_cookie = resp.headers.get("set-cookie", "")
    assert "session=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "samesite=lax" in set_cookie.lower()
    return resp


async def _db_users(async_engine) -> list[User]:
    factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with factory() as db:
        result = await db.execute(select(User))
        return result.scalars().all()


async def test_callback_valid_token_creates_user(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client
    holder["id_token"] = _make_id_token(
        rsa_keypair["private_pem"],
        email="new.google.user@example.com",
        sub="google-sub-111",
        name="New Google User",
    )

    await _callback(client)

    users = await _db_users(async_engine)
    created = [u for u in users if u.email == "new.google.user@example.com"]
    assert len(created) == 1
    assert created[0].google_id == "google-sub-111"
    assert created[0].display_name == "New Google User"


async def test_callback_tampered_signature_rejected(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client
    holder["id_token"] = _make_id_token(_other_private_pem(), kid=TEST_KID)

    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")

    assert resp.status_code in (302, 307)
    assert "error=invalid_token" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_expired_token_rejected(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client
    holder["id_token"] = _make_id_token(rsa_keypair["private_pem"], exp=int(time.time()) - 60)

    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")

    assert resp.status_code in (302, 307)
    assert "error=invalid_token" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_wrong_audience_rejected(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client
    holder["id_token"] = _make_id_token(rsa_keypair["private_pem"], aud="someone-elses-client")

    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")

    assert resp.status_code in (302, 307)
    assert "error=invalid_token" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_unverified_email_rejected(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client
    holder["id_token"] = _make_id_token(rsa_keypair["private_pem"], email_verified=False)

    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")

    assert resp.status_code in (302, 307)
    assert "error=invalid_token" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_malformed_token_rejected(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client
    holder["id_token"] = "not-a-real-jwt"

    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")

    assert resp.status_code in (302, 307)
    assert "error=invalid_token" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_missing_id_token_rejected(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client
    holder["id_token"] = ""

    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")

    assert resp.status_code in (302, 307)
    assert "error=token_exchange_failed" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_no_email_claim_rejected(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client
    holder["id_token"] = _make_id_token(
        rsa_keypair["private_pem"], email="", sub="google-sub-222"
    )

    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")

    assert resp.status_code in (302, 307)
    assert "error=no_email" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_token_exchange_failure_rejected(
    async_engine, oauth_callback_client, monkeypatch
):
    client, _ = oauth_callback_client

    async def _fail(request, **kwargs):
        from authlib.integrations.base_client import OAuthError

        raise OAuthError("exchange failed")

    monkeypatch.setattr(
        google_auth_module.oauth.google, "authorize_access_token", _fail
    )

    resp = await client.get("/api/auth/google/callback?code=abc123&state=test-state")

    assert resp.status_code in (302, 307)
    assert "error=token_exchange_failed" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_links_existing_user(async_engine, oauth_callback_client, rsa_keypair):
    client, holder = oauth_callback_client

    factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    from app.services.auth_service import hash_password

    async with factory() as db:
        user = User(
            email="existing.linked@example.com",
            password_hash=hash_password("password123"),
            display_name="Existing Name",
            google_id=None,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
        user_id = user.id

    holder["id_token"] = _make_id_token(
        rsa_keypair["private_pem"],
        email="existing.linked@example.com",
        sub="google-sub-333",
        name="Google Display Name",
    )

    await _callback(client)

    async with factory() as db:
        result = await db.execute(select(User).where(User.id == user_id))
        linked = result.scalar_one()
        assert linked.google_id == "google-sub-333"
        assert linked.display_name == "Existing Name"


async def test_callback_reuses_existing_google_linked_user(
    async_engine, oauth_callback_client, rsa_keypair
):
    client, holder = oauth_callback_client

    factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    from app.services.auth_service import hash_password

    async with factory() as db:
        db.add(
            User(
                email="already.linked@example.com",
                password_hash=hash_password("password123"),
                display_name="Already Linked",
                google_id="google-sub-444",
            )
        )
        await db.commit()

    holder["id_token"] = _make_id_token(
        rsa_keypair["private_pem"],
        email="already.linked@example.com",
        sub="google-sub-444",
    )

    await _callback(client)

    async with factory() as db:
        result = await db.execute(
            select(func.count()).select_from(User).where(User.email == "already.linked@example.com")
        )
        assert result.scalar_one() == 1


# ── SessionMiddleware & OAuth state (browser flow) tests ──────────────────


def test_session_middleware_installed():
    """SessionMiddleware must exist (Authlib's state handling needs
    ``request.session``) and must use a cookie name distinct from the app's
    own ``session`` authentication cookie."""
    from starlette.middleware.sessions import SessionMiddleware

    from app.main import app

    assert any(m.cls is SessionMiddleware for m in app.user_middleware)
    middleware = next(m for m in app.user_middleware if m.cls is SessionMiddleware)
    assert middleware.kwargs["session_cookie"] == "oauth_session"
    assert middleware.kwargs["same_site"] == "lax"
    assert middleware.kwargs["max_age"] == 300
    assert middleware.kwargs["secret_key"] == SESSION_SECRET
    assert middleware.kwargs["https_only"] is False


async def test_login_redirects_to_google_and_stores_state_in_session(oauth_state_client):
    client, _ = oauth_state_client

    resp = await client.get("/api/auth/google/login")
    assert resp.status_code in (302, 307)
    location = resp.headers["location"]
    assert location.startswith("https://accounts.google.com/o/oauth2/v2/auth")
    state = parse_qs(urlsplit(location).query)["state"][0]
    assert state

    set_cookie = resp.headers.get("set-cookie", "")
    assert "oauth_session=" in set_cookie
    assert "oauth_state=" not in set_cookie
    assert "httponly" in set_cookie.lower()
    assert "samesite=lax" in set_cookie.lower()
    assert "Max-Age=300" in set_cookie
    assert "secure" not in set_cookie.lower()

    session = _session_cookie_payload(set_cookie, "oauth_session")
    assert f"_state_google_{state}" in session


async def test_callback_full_flow_with_valid_state(
    async_engine, oauth_state_client, rsa_keypair
):
    client, holder = oauth_state_client
    holder["id_token"] = _make_id_token(
        rsa_keypair["private_pem"],
        email="state.flow@example.com",
        sub="google-state-1",
        name="State Flow",
    )

    state = await _login_state(client)

    resp = await client.get(f"/api/auth/google/callback?code=abc123&state={state}")

    assert resp.status_code in (302, 307)
    assert resp.headers["location"].endswith("/app")
    assert "session=" in resp.headers.get("set-cookie", "")

    users = await _db_users(async_engine)
    assert [u.email for u in users] == ["state.flow@example.com"]
    assert users[0].google_id == "google-state-1"
    assert users[0].display_name == "State Flow"


async def test_callback_missing_state_rejected(async_engine, oauth_state_client):
    client, _ = oauth_state_client

    resp = await client.get("/api/auth/google/callback?code=abc123")

    assert resp.status_code in (302, 307)
    assert "error=missing_state" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_mismatched_state_rejected(async_engine, oauth_state_client):
    client, _ = oauth_state_client

    resp = await client.get("/api/auth/google/callback?code=abc123&state=attacker-state")

    assert resp.status_code in (302, 307)
    assert "error=state_mismatch" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_state_must_match_session(async_engine, oauth_state_client):
    """A valid flow starts at /login; replaying with a different state must
    fail even though a state parameter is present."""
    client, _ = oauth_state_client
    state = await _login_state(client)
    assert state

    resp = await client.get(f"/api/auth/google/callback?code=abc123&state=other-{state}")

    assert resp.status_code in (302, 307)
    assert "error=state_mismatch" in resp.headers["location"]
    assert "session=" not in resp.headers.get("set-cookie", "")
    assert await _db_users(async_engine) == []


async def test_callback_state_is_single_use(async_engine, oauth_state_client, rsa_keypair):
    client, holder = oauth_state_client
    holder["id_token"] = _make_id_token(
        rsa_keypair["private_pem"],
        email="single.use@example.com",
        sub="google-single-1",
    )

    state = await _login_state(client)

    first = await client.get(f"/api/auth/google/callback?code=abc123&state={state}")
    assert first.status_code in (302, 307)
    assert first.headers["location"].endswith("/app")
    assert "session=" in first.headers.get("set-cookie", "")

    second = await client.get(f"/api/auth/google/callback?code=abc123&state={state}")
    assert second.status_code in (302, 307)
    assert "error=state_mismatch" in second.headers["location"]
    assert "session=" not in second.headers.get("set-cookie", "")


async def test_session_cookie_secure_flag_follows_environment(
    async_engine, oauth_state_client, rsa_keypair, monkeypatch
):
    from app.config import APP_SETTINGS

    client, holder = oauth_state_client
    holder["id_token"] = _make_id_token(
        rsa_keypair["private_pem"],
        email="secure.flag@example.com",
        sub="google-secure-1",
    )

    state = await _login_state(client)
    resp = await client.get(f"/api/auth/google/callback?code=abc123&state={state}")
    assert resp.headers["location"].endswith("/app")
    assert "secure" not in resp.headers.get("set-cookie", "").lower()

    monkeypatch.setattr(APP_SETTINGS, "cookie_secure", True)
    state = await _login_state(client)
    resp = await client.get(f"/api/auth/google/callback?code=abc123&state={state}")
    assert resp.headers["location"].endswith("/app")
    assert "secure" in resp.headers.get("set-cookie", "").lower()


# ── Source-scan guards ─────────────────────────────────────────────────────


def test_no_insecure_decode_in_google_auth():
    source = pathlib.Path(google_auth_module.__file__).read_text(encoding="utf-8")
    assert "jose_jwt" not in source
    assert "decode(" not in source
    assert "verify=False" not in source
    assert "signature=False" not in source


def test_no_unverified_jwt_decode_in_routers():
    routers_dir = pathlib.Path(google_auth_module.__file__).resolve().parent
    for path in routers_dir.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "jose_jwt" not in text, path
        assert "decode(..., None)" not in text, path
        assert "verify=False" not in text, path