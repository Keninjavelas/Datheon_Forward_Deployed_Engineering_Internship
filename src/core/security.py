"""Signed identity claims; callers must never supply access scope in request bodies."""

from datetime import datetime, timedelta, timezone

import jwt
from pydantic import BaseModel, Field

from src.core.config import Settings, get_settings


class Identity(BaseModel):
    sub: str = Field(min_length=1)
    department: str = Field(min_length=1)
    clearance_tier: int = Field(ge=1, le=4)


def create_dev_token(
    identity: Identity, settings: Settings | None = None, expires_minutes: int = 60
) -> str:
    """Create a signed development token; deployers must replace the secret."""
    settings = settings or get_settings()
    payload = identity.model_dump()
    payload["exp"] = datetime.now(timezone.utc) + timedelta(minutes=expires_minutes)
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_token(token: str, settings: Settings | None = None) -> Identity:
    settings = settings or get_settings()
    payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    return Identity.model_validate(payload)
