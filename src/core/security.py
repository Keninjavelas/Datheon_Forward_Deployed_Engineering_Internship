"""Signed identity claims; callers never supply scope in request bodies."""

from datetime import datetime, timedelta, timezone

import jwt
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.core.config import Settings, get_settings


class AuthenticationError(ValueError):
    """A bearer token is missing, malformed, expired, or untrusted."""


class UserClaims(BaseModel):
    user_id: str = Field(min_length=1)
    department: str = Field(min_length=1)
    clearance_tier: int = Field(ge=1, le=4)

    @field_validator("user_id", "department")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


def create_dev_token(
    user_id: str,
    department: str,
    clearance_tier: int,
    secret_key: str | None = None,
    *,
    expires_minutes: int = 60,
    settings: Settings | None = None,
) -> str:
    """Create a short-lived HS256 token for local tests and benchmarks."""
    if expires_minutes <= 0:
        raise ValueError("expires_minutes must be positive")
    claims = UserClaims(user_id=user_id, department=department, clearance_tier=clearance_tier)
    secret = secret_key if secret_key is not None else (settings or get_settings()).jwt_secret
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("JWT signing secret must be at least 32 bytes")
    payload = claims.model_dump()
    payload["sub"] = claims.user_id
    payload["exp"] = datetime.now(timezone.utc) + timedelta(minutes=expires_minutes)
    return jwt.encode(payload, secret, algorithm="HS256")


def decode_bearer_token(
    authorization_header: str | None,
    *,
    secret_key: str | None = None,
    settings: Settings | None = None,
) -> UserClaims:
    parts = (authorization_header or "").split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise AuthenticationError("A valid Bearer token is required")
    secret = secret_key if secret_key is not None else (settings or get_settings()).jwt_secret
    if len(secret.encode("utf-8")) < 32:
        raise AuthenticationError("JWT verification secret must be at least 32 bytes")
    try:
        payload = jwt.decode(
            parts[1],
            secret,
            algorithms=["HS256"],
            options={"require": ["exp", "sub", "user_id", "department", "clearance_tier"]},
        )
        claims = UserClaims.model_validate(payload)
        if payload["sub"] != claims.user_id:
            raise AuthenticationError("Token subject mismatch")
        return claims
    except (jwt.PyJWTError, ValidationError, TypeError, KeyError) as exc:
        raise AuthenticationError("Invalid or expired Bearer token") from exc


def decode_token(token: str, settings: Settings | None = None) -> UserClaims:
    """Compatibility helper for callers that already extracted the Bearer value."""
    return decode_bearer_token(f"Bearer {token}", settings=settings)
