from __future__ import annotations

import asyncio
import logging
import os
import secrets
from typing import Any

from authlib.integrations.base_client import OAuthError
from authlib.integrations.base_client.errors import MismatchingStateError
from authlib.integrations.starlette_client import OAuth
from fastapi import APIRouter, Request
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from starlette.responses import RedirectResponse

from app.config import APP_SETTINGS
from app.database import AsyncSessionLocal
from app.models.db_models import User
from app.services.auth_service import (
    create_session_token,
    get_user_by_email,
    hash_password,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth/google", tags=["Authentication"])

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
APP_URL = APP_SETTINGS.app_url
REDIRECT_URI = f"{APP_URL}/api/auth/google/callback"


def _verify_google_id_token(token: str) -> dict[str, Any]:
    """Cryptographically verify a Google ID token and return its claims.

    Uses Google's official ``google-auth`` OpenID Connect verification
    (``google.oauth2.id_token.verify_oauth2_token``), which:
      * fetches Google's current public signing keys from Google's OAuth2
        certs/JWKS endpoint (key rotation is handled by the SDK),
      * verifies the token's signature against those keys,
      * validates the issuer (``accounts.google.com``),
      * validates the audience against the configured Google OAuth client ID,
      * validates ``iat``/``exp`` time validity.

    Raises:
        google.auth.exceptions.GoogleAuthError / ValueError / jwt.PyJWTError
        when the token cannot be trusted.
    """
    request = google_requests.Request()
    return google_id_token.verify_oauth2_token(
        token,
        request,
        audience=GOOGLE_CLIENT_ID,
    )

oauth = OAuth()
oauth.register(
    name="google",
    client_id=GOOGLE_CLIENT_ID,
    client_secret=GOOGLE_CLIENT_SECRET,
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={
        "scope": "openid email profile",
        "access_type": "offline",
        "prompt": "consent",
    },
)


@router.get("/login")
async def google_login(request: Request):
    if not GOOGLE_CLIENT_ID:
        return RedirectResponse(url=f"{APP_URL}/login?error=not_configured")

    # Generate a fresh state token; Authlib persists it in the signed
    # ``oauth_session`` cookie and echoes it in the authorization URL, so the
    # callback can prove the response came from the browser that started the
    # flow (CSRF protection, RFC 6749 s10.12).
    state = secrets.token_urlsafe(32)
    return await oauth.google.authorize_redirect(
        request, REDIRECT_URI, state=state
    )


@router.get("/callback")
async def google_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    if error:
        logger.warning("Google OAuth error: %s", error)
        return RedirectResponse(url=f"{APP_URL}/login?error=google_auth_denied")

    if not code:
        return RedirectResponse(url=f"{APP_URL}/login?error=missing_code")

    if not state:
        return RedirectResponse(url=f"{APP_URL}/login?error=missing_state")

    try:
        # Authlib validates the ``state`` query parameter against the state
        # stored in the signed session during /login; a missing, stale, or
        # mismatched state raises MismatchingStateError before any token is
        # exchanged, so the callback fails closed.
        token = await oauth.google.authorize_access_token(request)
    except MismatchingStateError:
        logger.warning("Google OAuth state mismatch; refusing callback")
        return RedirectResponse(url=f"{APP_URL}/login?error=state_mismatch")
    except OAuthError as exc:
        logger.error("OAuth token exchange failed: %s", type(exc).__name__)
        return RedirectResponse(url=f"{APP_URL}/login?error=token_exchange_failed")
    except Exception as exc:
        logger.error("OAuth token exchange unexpected error: %s", type(exc).__name__)
        return RedirectResponse(url=f"{APP_URL}/login?error=token_exchange_failed")

    id_token = token.get("id_token")
    if not id_token:
        logger.error("No id_token in Google response")
        return RedirectResponse(url=f"{APP_URL}/login?error=token_exchange_failed")

    try:
        payload = await asyncio.to_thread(_verify_google_id_token, id_token)
    except Exception as exc:
        logger.error("Google ID token verification failed: %s", type(exc).__name__)
        return RedirectResponse(url=f"{APP_URL}/login?error=invalid_token")

    google_id = payload.get("sub")
    email = payload.get("email", "")
    name = payload.get("name", "")

    if not email:
        return RedirectResponse(url=f"{APP_URL}/login?error=no_email")

    if payload.get("email_verified") is not True:
        logger.warning("Google account email is not verified; refusing Google login")
        return RedirectResponse(url=f"{APP_URL}/login?error=invalid_token")

    async with AsyncSessionLocal() as db:
        user = await get_user_by_email(db, email)

        if user:
            if not user.google_id:
                user.google_id = google_id
                if name and not user.display_name:
                    user.display_name = name
                await db.commit()
        else:
            user = User(
                email=email,
                password_hash=hash_password(secrets.token_urlsafe(32)),
                display_name=name or email.split("@")[0],
                google_id=google_id,
            )
            db.add(user)
            await db.commit()
            await db.refresh(user)
            logger.info("New user via Google OAuth: id=%d email=%s", user.id, email)

        session_token = create_session_token(user.id, remember_me=True)

    response = RedirectResponse(url=f"{APP_URL}/app")
    response.set_cookie(
        key="session",
        value=session_token,
        max_age=30 * 24 * 3600,
        httponly=True,
        samesite="lax",
        secure=APP_SETTINGS.cookie_secure,
        path="/",
    )
    return response
