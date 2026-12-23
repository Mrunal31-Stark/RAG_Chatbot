"""Registration, login, and session routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from utils.accounts import (
    User,
    UsernameTakenError,
    authenticate,
    create_session,
    create_user,
    delete_session,
    get_session_user,
)


router = APIRouter(tags=["Auth"])

MAX_USERNAME_LENGTH = 64
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72  # bcrypt's limit


class AuthRequest(BaseModel):
    """Request payload for register/login."""

    model_config = ConfigDict(extra="forbid")

    username: str | None = None
    password: str | None = None


class SessionRequest(BaseModel):
    """Request payload that identifies a session."""

    model_config = ConfigDict(extra="forbid")

    sessionId: str


class UserResponse(BaseModel):
    """The signed-in user."""

    username: str
    role: str


class AuthResponse(UserResponse):
    """Auth response payload."""

    sessionId: str


def _validate_credentials(username: str | None, password: str | None) -> tuple[str, str]:
    cleaned_username = (username or "").strip()
    cleaned_password = (password or "").strip()

    if not cleaned_username:
        raise HTTPException(status_code=400, detail="username is required.")
    if not cleaned_password:
        raise HTTPException(status_code=400, detail="password is required.")
    if len(cleaned_username) > MAX_USERNAME_LENGTH:
        raise HTTPException(status_code=400, detail="username is too long.")
    if len(cleaned_password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise HTTPException(status_code=400, detail="password is too long.")

    return cleaned_username, cleaned_password


def _start_session(user: User) -> AuthResponse:
    return AuthResponse(sessionId=create_session(user), username=user.username, role=user.role)


@router.post("/api/register", response_model=AuthResponse)
def register(request: AuthRequest) -> AuthResponse:
    """Register an employee account. Roles are granted with scripts/set_role.py."""
    username, password = _validate_credentials(request.username, request.password)
    if len(password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"password must have at least {MIN_PASSWORD_LENGTH} characters.",
        )

    try:
        user = create_user(username, password)
    except UsernameTakenError as exc:
        raise HTTPException(status_code=409, detail="username already exists.") from exc
    return _start_session(user)


@router.post("/api/login", response_model=AuthResponse)
def login(request: AuthRequest) -> AuthResponse:
    """Authenticate a user."""
    username, password = _validate_credentials(request.username, request.password)

    user = authenticate(username, password)
    if user is None:
        raise HTTPException(status_code=401, detail="invalid username or password.")
    return _start_session(user)


@router.post("/api/session", response_model=UserResponse)
def current_session(request: SessionRequest) -> UserResponse:
    """Return the user of a session, or 401 if it has ended."""
    user = get_session_user(request.sessionId)
    if user is None:
        raise HTTPException(status_code=401, detail="session has expired.")
    return UserResponse(username=user.username, role=user.role)


@router.post("/api/logout", status_code=204)
def logout(request: SessionRequest) -> None:
    """End a session."""
    delete_session(request.sessionId)
