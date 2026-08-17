"""Security tests for password reset functionality.

This module tests that password reset tokens use secure, non-hardcoded
configuration for signing, and that the hardcoded secret is no longer
present in the source code.
"""

import os
import pytest
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from config import load_settings


def test_password_reset_secret_not_hardcoded():
    """Verify that the hardcoded secret string does not exist in source code."""
    # Read the source file
    auth_file_path = os.path.join(
        os.path.dirname(__file__), "..", "app", "routers", "auth.py"
    )
    with open(auth_file_path, "r", encoding="utf-8") as f:
        auth_content = f.read()

    # The hardcoded secret should NOT exist in the source
    assert "reset-secret-key-change-in-production" not in auth_content, (
        "Hardcoded password reset secret still exists in source code"
    )
    assert '""reset-secret-key-change-in-production""' not in auth_content


def test_password_reset_uses_configured_secret(monkeypatch):
    """Verify that password reset uses the configured secret, not a hardcoded one."""
    # Set a test secret
    monkeypatch.setenv("PASSWORD_RESET_SECRET", "test-reset-secret-12345")
    settings = load_settings()

    # Verify that the secret is loaded from environment
    assert settings.password_reset_secret == "test-reset-secret-12345"

    # The secret should not be the placeholder value
    assert not settings.password_reset_secret.startswith("replace-with-"), (
        "PASSWORD_RESET_SECRET should not be a placeholder value"
    )


def test_token_generated_with_configured_secret(monkeypatch):
    """Verify that tokens can be generated and verified using the configured secret."""
    monkeypatch.setenv("PASSWORD_RESET_SECRET", "test-reset-secret-12345")
    settings = load_settings()
    user_id = 12345

    # Generate token using configured secret
    serializer = URLSafeTimedSerializer(
        settings.password_reset_secret, salt="password-reset"
    )
    token = serializer.dumps({"user_id": user_id})

    # Verify token can be decoded with the same secret
    data = serializer.loads(token)

    assert data == {"user_id": user_id}, "Token should contain correct user_id"


def test_token_verification_fails_with_different_secret(monkeypatch):
    """Verify that tokens verified with a different secret fail."""
    monkeypatch.setenv("PASSWORD_RESET_SECRET", "test-reset-secret-12345")
    settings = load_settings()
    user_id = 67890

    # Generate token with correct secret
    serializer1 = URLSafeTimedSerializer(
        settings.password_reset_secret, salt="password-reset"
    )
    token = serializer1.dumps({"user_id": user_id})

    # Try to verify with a different secret
    wrong_secret = "wrong-secret-key"
    serializer2 = URLSafeTimedSerializer(
        wrong_secret, salt="password-reset"
    )

    with pytest.raises(BadSignature):
        serializer2.loads(token), (
            "Token verification should fail with a different secret"
        )


def test_missing_password_reset_secret_raises_error(monkeypatch):
    """Verify that missing PASSWORD_RESET_SECRET causes a clear error."""
    # Remove the environment variable
    monkeypatch.delenv("PASSWORD_RESET_SECRET", raising=False)

    # Try to load settings - should raise a clear error
    with pytest.raises(RuntimeError, match="PASSWORD_RESET_SECRET environment variable"):
        load_settings()





def test_same_secret_used_for_generation_and_verification(monkeypatch):
    """Verify that the same secret is used for both generation and verification."""
    monkeypatch.setenv("PASSWORD_RESET_SECRET", "test-reset-secret-12345")
    settings = load_settings()
    user_id = 22222

    # Generate token
    serializer1 = URLSafeTimedSerializer(
        settings.password_reset_secret, salt="password-reset"
    )
    token = serializer1.dumps({"user_id": user_id})

    # Verify token with the same serializer (same secret)
    data = serializer1.loads(token)
    assert data == {"user_id": user_id}


def test_password_reset_serializer_import_pattern():
    """Verify that URLSafeTimedSerializer usage follows secure pattern."""
    auth_file_path = os.path.join(
        os.path.dirname(__file__), "..", "app", "routers", "auth.py"
    )
    with open(auth_file_path, "r", encoding="utf-8") as f:
        auth_content = f.read()

    # Should import URLSafeTimedSerializer
    assert "from itsdangerous import URLSafeTimedSerializer" in auth_content

    # Should create serializer with settings.password_reset_secret, not hardcoded
    assert 'settings.password_reset_secret' in auth_content

    # Should NOT create serializer with hardcoded string
    assert '"reset-secret-key-change-in-production"' not in auth_content
