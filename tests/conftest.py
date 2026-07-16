from __future__ import annotations

import os
from pathlib import Path

import pytest

from code_lens_agent.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Return a Settings instance pointing to a temp directory."""
    return Settings(
        data_dir=str(tmp_path / "data"),
        cache_dir=str(tmp_path / "cache"),
        anthropic_api_key="test-key",
        voyage_api_key="test-key",
        cohere_api_key="test-key",
        chunk_target_tokens=200,
        chunk_max_tokens=800,
        chunk_min_tokens=20,
        embedding_batch_size=10,
    )


@pytest.fixture
def sample_repo_path(tmp_path: Path) -> Path:
    """Create a tiny sample repository for testing."""
    repo = tmp_path / "sample_repo"
    repo.mkdir()

    # Python files
    (repo / "main.py").write_text(
        '''"""Entry point."""
from app.auth import authenticate
from app.models import User

def main():
    """Run the application."""
    user = authenticate("admin", "password")
    if user:
        print(f"Welcome, {user.name}")
    else:
        print("Authentication failed")
'''
    )

    app_dir = repo / "app"
    app_dir.mkdir()
    (app_dir / "__init__.py").write_text("")

    (app_dir / "auth.py").write_text(
        '''"""Authentication module."""
from app.models import User
from app.db import get_user_by_username

MAX_ATTEMPTS = 5

def authenticate(username: str, password: str) -> User | None:
    """Authenticate a user. Returns User on success, None on failure.

    Users are locked out after 5 failed login attempts.
    """
    user = get_user_by_username(username)
    if user is None:
        return None
    if user.failed_attempts >= MAX_ATTEMPTS:
        raise ValueError("Account locked")
    if user.check_password(password):
        user.failed_attempts = 0
        return user
    user.failed_attempts += 1
    return None
'''
    )

    (app_dir / "models.py").write_text(
        '''"""Data models."""
from dataclasses import dataclass, field

@dataclass
class User:
    """Represents an application user."""
    id: int
    username: str
    name: str
    password_hash: str
    failed_attempts: int = 0

    def check_password(self, password: str) -> bool:
        """Verify a plaintext password against the stored hash."""
        import hashlib
        return hashlib.sha256(password.encode()).hexdigest() == self.password_hash
'''
    )

    (app_dir / "db.py").write_text(
        '''"""Database access layer."""
from app.models import User

_USERS: dict[str, User] = {}

def get_user_by_username(username: str) -> User | None:
    """Look up a user by their username."""
    return _USERS.get(username)

def save_user(user: User) -> None:
    """Persist a user record."""
    _USERS[user.username] = user
'''
    )

    return repo
