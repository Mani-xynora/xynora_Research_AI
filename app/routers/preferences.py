from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.exceptions import NotFoundError
from app.models.db_models import UserPreference
from app.models.schemas import PreferenceOut, PreferenceUpdate
from app.routers.auth import get_current_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/preferences", tags=["Preferences"])


@router.get("", response_model=list[PreferenceOut])
async def list_preferences(
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> list[PreferenceOut]:
    result = await db.execute(select(UserPreference))
    prefs = result.scalars().all()
    return [
        PreferenceOut(key=p.key, value=p.value, updated_at=p.updated_at)
        for p in prefs
    ]


@router.get("/{key}", response_model=PreferenceOut)
async def get_preference(
    key: str,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> PreferenceOut:
    result = await db.execute(
        select(UserPreference).where(UserPreference.key == key)
    )
    pref = result.scalar_one_or_none()
    if not pref:
        raise NotFoundError("Preference", key)
    return PreferenceOut(key=pref.key, value=pref.value, updated_at=pref.updated_at)


@router.put("/{key}", response_model=PreferenceOut)
async def update_preference(
    key: str,
    body: PreferenceUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> PreferenceOut:
    result = await db.execute(
        select(UserPreference).where(UserPreference.key == key)
    )
    pref = result.scalar_one_or_none()
    if pref:
        pref.value = body.value
    else:
        pref = UserPreference(key=key, value=body.value)
        db.add(pref)
    await db.commit()
    await db.refresh(pref)
    return PreferenceOut(key=pref.key, value=pref.value, updated_at=pref.updated_at)


@router.delete("/{key}", status_code=204)
async def delete_preference(
    key: str,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user),
) -> None:
    result = await db.execute(
        select(UserPreference).where(UserPreference.key == key)
    )
    pref = result.scalar_one_or_none()
    if not pref:
        raise NotFoundError("Preference", key)
    await db.delete(pref)
    await db.commit()
