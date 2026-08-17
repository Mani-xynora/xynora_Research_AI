from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from config import PROJECT_ROOT

# Public URL of the application. Used for the Google OAuth redirect URI and to
# decide whether the app is served over HTTPS (production) or HTTP (development).
_DEFAULT_APP_URL = os.getenv("APP_URL", "http://localhost:8000")

# Cookies carry the Secure flag only when served over HTTPS. By default this is
# derived from the APP_URL scheme; COOKIE_SECURE can override it explicitly
# (e.g. behind a TLS-terminating proxy that keeps APP_URL on http internally).
_DEFAULT_COOKIE_SECURE = (
    os.getenv("COOKIE_SECURE", "true" if _DEFAULT_APP_URL.startswith("https://") else "false")
    .strip()
    .lower()
    in ("1", "true", "yes", "on")
)

# Secret that signs the OAuth state session cookie (Starlette SessionMiddleware).
# Reuses the app's centralized secret by default; SESSION_SECRET may be set to
# dedicate a separate secret to cookie signing.
SESSION_SECRET: str = os.getenv("SESSION_SECRET", "") or os.getenv("PASSWORD_RESET_SECRET", "")


@dataclass
class AppSettings:
    database_url: str = f"sqlite+aiosqlite:///{PROJECT_ROOT / 'data' / 'research.db'}"

    app_url: str = _DEFAULT_APP_URL
    cookie_secure: bool = _DEFAULT_COOKIE_SECURE

    upload_dir: Path = PROJECT_ROOT / "uploads"

    cors_origins: list[str] = field(default_factory=lambda: os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:8000"
    ).split(","))

    max_upload_size_mb: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))

    title: str = "AI Research Employee API"
    version: str = "1.1.0"
    description: str = (
        "Production-ready API for the AI Research Employee. "
        "Search the web, upload documents, generate reports, and export as PDF or Markdown."
    )


APP_SETTINGS = AppSettings()
