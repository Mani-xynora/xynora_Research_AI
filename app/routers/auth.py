from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import APP_SETTINGS
from app.database import get_db
from app.models.schemas import (
    AuthResponse,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    RegisterRequest,
    ResetPasswordRequest,
    UserOut,
)
from app.services.auth_service import (
    create_csrf_token,
    create_session_token,
    create_user,
    get_user_by_email,
    get_user_by_id,
    hash_password,
    verify_password,
    verify_session_token,
)
from config import Settings, load_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _get_settings() -> Settings:
    """Load and validate settings for authentication."""
    settings = load_settings()
    if not settings.password_reset_secret:
        raise RuntimeError(
            "PASSWORD_RESET_SECRET environment variable is not set. "
            "This is required for password reset functionality."
        )
    return settings


def _set_auth_cookie(response: Response, token: str, remember_me: bool = False) -> None:
    max_age = 30 * 24 * 3600 if remember_me else 24 * 3600
    response.set_cookie(
        key="session",
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=APP_SETTINGS.cookie_secure,
        path="/",
    )


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Any:
    token = request.cookies.get("session")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    user_id = verify_session_token(token)
    if user_id is None:
        raise HTTPException(status_code=401, detail="Invalid session")
    user = await get_user_by_id(db, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return user


@router.post("/register", response_model=AuthResponse)
async def register(
    body: RegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> AuthResponse:
    existing = await get_user_by_email(db, body.email)
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")

    await create_user(db, body.email, body.password, body.display_name)

    return AuthResponse(
        success=True,
        message="Account created successfully. Please log in.",
        user=None,
        redirect="/login",
    )


@router.post("/login", response_model=AuthResponse)
async def login(
    body: LoginRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> AuthResponse:
    user = await get_user_by_email(db, body.email)
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account is disabled")

    token = create_session_token(user.id, remember_me=body.remember_me)
    _set_auth_cookie(response, token, remember_me=body.remember_me)

    return AuthResponse(
        success=True,
        message="Logged in successfully",
        user=UserOut.model_validate(user),
        redirect="/app",
    )


@router.post("/logout")
async def logout(response: Response) -> dict[str, bool]:
    response.delete_cookie(
        "session",
        path="/",
        httponly=True,
        samesite="lax",
        secure=APP_SETTINGS.cookie_secure,
    )
    return {"success": True}


@router.get("/me", response_model=UserOut)
async def get_me(
    current_user: Any = Depends(get_current_user),
) -> UserOut:
    return UserOut.model_validate(current_user)


@router.get("/csrf")
async def get_csrf() -> dict[str, str]:
    return {"csrf_token": create_csrf_token()}


@router.post("/forgot-password")
async def forgot_password(
    body: ForgotPasswordRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, bool]:
    user = await get_user_by_email(db, body.email)
    if not user:
        return {"success": True}
    settings = _get_settings()
    from itsdangerous import URLSafeTimedSerializer
    reset_serializer = URLSafeTimedSerializer(
        settings.password_reset_secret, salt="password-reset"
    )
    token = reset_serializer.dumps({"user_id": user.id})
    logger.info("Password reset token for %s: %s", body.email, token)
    return {"success": True}


@router.post("/reset-password")
async def reset_password(
    body: ResetPasswordRequest,
    db: AsyncSession = Depends(get_db),
) -> AuthResponse:
    settings = _get_settings()
    from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
    reset_serializer = URLSafeTimedSerializer(
        settings.password_reset_secret, salt="password-reset"
    )
    try:
        data = reset_serializer.loads(body.token, max_age=3600)
        user_id = data.get("user_id")
    except (BadSignature, SignatureExpired):
        raise HTTPException(status_code=400, detail="Invalid or expired reset token")

    user = await get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    user.password_hash = hash_password(body.password)
    await db.commit()
    return AuthResponse(success=True, message="Password reset successfully")


@router.post("/change-password")
async def change_password(
    body: ChangePasswordRequest,
    current_user: Any = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> AuthResponse:
    if not verify_password(body.current_password, current_user.password_hash):
        raise HTTPException(status_code=400, detail="Current password is incorrect")

    current_user.password_hash = hash_password(body.new_password)
    await db.commit()
    return AuthResponse(success=True, message="Password changed successfully")
