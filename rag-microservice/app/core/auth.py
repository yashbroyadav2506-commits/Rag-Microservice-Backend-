import base64
import hashlib
import hmac
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generator
from uuid import uuid4

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError

AUTH_DB_PATH = Path(os.getenv("AUTH_DB_PATH", os.path.join(os.getcwd(), "auth.db")))
PASSWORD_ITERATIONS = 310_000
TOKEN_LIFETIME = timedelta(hours=1)
bearer_scheme = HTTPBearer(auto_error=False)


@contextmanager
def _connect() -> Generator[sqlite3.Connection, None, None]:
    AUTH_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(AUTH_DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL
            )
            """
        )
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS)
    return "pbkdf2_sha256${}${}${}".format(
        PASSWORD_ITERATIONS,
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    )


def _verify_password(password: str, encoded_hash: str) -> bool:
    algorithm, iterations, encoded_salt, encoded_digest = encoded_hash.split("$", 3)
    if algorithm != "pbkdf2_sha256":
        return False
    salt = base64.urlsafe_b64decode(encoded_salt.encode("ascii"))
    expected_digest = base64.urlsafe_b64decode(encoded_digest.encode("ascii"))
    actual_digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, int(iterations)
    )
    return hmac.compare_digest(actual_digest, expected_digest)


def create_user(username: str, password: str) -> dict[str, str]:
    normalized_username = username.strip().lower()
    user = {"id": str(uuid4()), "username": normalized_username}
    try:
        with _connect() as connection:
            connection.execute(
                "INSERT INTO users (id, username, password_hash) VALUES (?, ?, ?)",
                (user["id"], user["username"], _hash_password(password)),
            )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="That username is already registered.",
        ) from exc
    return user


def authenticate_user(username: str, password: str) -> dict[str, str] | None:
    with _connect() as connection:
        user = connection.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()
    if user is None or not _verify_password(password, user["password_hash"]):
        return None
    return {"id": user["id"], "username": user["username"]}


def _jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY")
    if not secret or len(secret) < 32:
        raise RuntimeError("JWT_SECRET_KEY must contain at least 32 characters.")
    return secret


def ensure_jwt_configured() -> None:
    _jwt_secret()


def create_access_token(user_id: str) -> str:
    expires_at = datetime.now(timezone.utc) + TOKEN_LIFETIME
    return jwt.encode({"sub": user_id, "exp": expires_at}, _jwt_secret(), algorithm="HS256")


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, str]:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None:
        raise unauthorized
    try:
        payload: dict[str, Any] = jwt.decode(
            credentials.credentials, _jwt_secret(), algorithms=["HS256"]
        )
        user_id = payload.get("sub")
        if not isinstance(user_id, str):
            raise unauthorized
    except InvalidTokenError as exc:
        raise unauthorized from exc

    with _connect() as connection:
        user = connection.execute(
            "SELECT id, username FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    if user is None:
        raise unauthorized
    return {"id": user["id"], "username": user["username"]}
