from __future__ import annotations

import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import User

logger = logging.getLogger(__name__)

SECRET_KEY = secrets.token_hex(32)
serializer = URLSafeTimedSerializer(SECRET_KEY, salt="auth-session")


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def create_session_token(user_id: int, remember_me: bool = False) -> str:
    max_age = 30 * 24 * 3600 if remember_me else 24 * 3600
    data: dict[str, Any] = {"user_id": user_id, "exp": (datetime.now(timezone.utc) + timedelta(seconds=max_age)).timestamp()}
    return serializer.dumps(data)


def verify_session_token(token: str) -> int | None:
    try:
        data = serializer.loads(token, max_age=30 * 24 * 3600)
        user_id = data.get("user_id")
        if user_id is None:
            return None
        return int(user_id)
    except (BadSignature, SignatureExpired, ValueError, TypeError):
        return None


def create_csrf_token() -> str:
    return secrets.token_hex(32)


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    result = await db.execute(select(User).where(User.email == email))
    return result.scalar_one_or_none()


async def get_user_by_id(db: AsyncSession, user_id: int) -> User | None:
    result = await db.execute(select(User).where(User.id == user_id))
    return result.scalar_one_or_none()


async def create_user(
    db: AsyncSession,
    email: str,
    password: str,
    display_name: str | None = None,
    google_id: str | None = None,
) -> User:
    user = User(
        email=email,
        password_hash=hash_password(password),
        display_name=display_name or email.split("@")[0],
        google_id=google_id,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    logger.info("User created: id=%d email=%s", user.id, user.email)
    return user
