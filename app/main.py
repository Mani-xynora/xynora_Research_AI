from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.config import APP_SETTINGS, SESSION_SECRET
from app.database import init_db
from app.exceptions import (
    AppException,
    app_exception_handler,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.logging_config import configure_logging
from app.middleware import RequestIDMiddleware
from app.routers import auth, chat, documents, google_auth, preferences, reports, search

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting AI Research Employee API...")
    await init_db()
    for directory in (Path("uploads"), Path("output"), Path("reports"), Path("data")):
        directory.mkdir(parents=True, exist_ok=True)
    yield
    logger.info("Shutting down AI Research Employee API.")


app = FastAPI(
    title=APP_SETTINGS.title,
    version=APP_SETTINGS.version,
    description=APP_SETTINGS.description,
    lifespan=lifespan,
)

# ── Middleware ──────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=APP_SETTINGS.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestIDMiddleware)

# Server-side session store for the Google OAuth state parameter (Authlib's
# Starlette integration persists OAuth state in ``request.session`` and
# validates it on callback). The cookie name is deliberately NOT ``session``,
# which is the app's own authentication cookie, to avoid clobbering it.
# A short lifetime keeps the state window tight (the state itself also carries
# its own expiry inside the session).
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    session_cookie="oauth_session",
    max_age=300,
    same_site="lax",
    https_only=APP_SETTINGS.cookie_secure,
)
if not SESSION_SECRET:
    logger.warning(
        "SESSION_SECRET/PASSWORD_RESET_SECRET is not set; "
        "OAuth state cookies will not be securely signed"
    )

# ── Exception Handlers ─────────────────────────────────────────────────

app.add_exception_handler(AppException, app_exception_handler)
app.add_exception_handler(HTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)

# ── Routers ────────────────────────────────────────────────────────────

app.include_router(auth.router)
app.include_router(google_auth.router)
app.include_router(search.router)
app.include_router(documents.router)
app.include_router(reports.router)
app.include_router(chat.router)
app.include_router(preferences.router)

# ── Static files ───────────────────────────────────────────────────────

static_path = Path(__file__).resolve().parent / "static"
static_path.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


# ── Health & Info ──────────────────────────────────────────────────────


@app.get("/health", tags=["System"])
async def health_check() -> dict[str, str]:
    return {"status": "ok", "version": APP_SETTINGS.version}


@app.get("/login", tags=["System"])
async def login_page():
    login = static_path / "login.html"
    if login.exists():
        return FileResponse(str(login), media_type="text/html")
    return {"error": "Login page not found"}


@app.get("/app", tags=["System"])
async def app_dashboard(request: Request):
    from app.services.auth_service import verify_session_token
    token = request.cookies.get("session")
    if not token or verify_session_token(token) is None:
        return RedirectResponse(url="/login", status_code=302)
    dashboard = static_path / "dashboard.html"
    if dashboard.exists():
        return FileResponse(str(dashboard), media_type="text/html")
    return {"error": "Dashboard not found"}


@app.get("/", tags=["System"])
async def root():
    index = static_path / "index.html"
    if index.exists():
        return FileResponse(str(index), media_type="text/html")
    return {"name": APP_SETTINGS.title, "version": APP_SETTINGS.version, "docs": "/docs"}
