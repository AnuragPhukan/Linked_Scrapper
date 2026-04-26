import logging
import os
import secrets
from datetime import timedelta
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None and str(value).strip() else default
    except (TypeError, ValueError):
        return default


_DEFAULT_DEV_KEY = "dev-change-me"


def _resolve_secret_key() -> str:
    raw = os.environ.get("SECRET_KEY", "").strip()
    flask_env = os.environ.get("FLASK_ENV", "").lower()
    is_prod = flask_env == "production" or _bool(os.environ.get("PRODUCTION"))
    if not raw or raw == _DEFAULT_DEV_KEY:
        if is_prod:
            raise RuntimeError(
                "SECRET_KEY is missing or set to the default. Set a strong, "
                "random SECRET_KEY environment variable before running in production."
            )
        # Dev: generate a per-process random key. Sessions won't survive a
        # restart, which is the right default for a local dev box (and surfaces
        # missing config loudly).
        log.warning(
            "SECRET_KEY not set — using a random per-process key. "
            "Sessions will be invalidated on restart."
        )
        return secrets.token_urlsafe(48)
    return raw


class Config:
    SECRET_KEY = _resolve_secret_key()

    # Session cookie hardening. SameSite=Lax blocks third-party POSTs from
    # carrying our session cookie, which is the main CSRF vector for this app.
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    # Browsers refuse Secure cookies on plain HTTP, so only enable it when the
    # app is actually served over HTTPS (Render does this automatically; for
    # local dev we leave it off so the cookie still works on localhost:5000).
    SESSION_COOKIE_SECURE = _bool(
        os.environ.get("SESSION_COOKIE_SECURE"),
        default=os.environ.get("FLASK_ENV", "").lower() == "production",
    )
    PERMANENT_SESSION_LIFETIME = timedelta(days=14)

    # Limit form bodies to a sensible size (1 MiB). Stops a malicious client
    # from POSTing gigabytes into the LinkedIn URL textarea.
    MAX_CONTENT_LENGTH = 1 * 1024 * 1024

    MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/linkscrapper")
    MONGODB_DB = os.environ.get("MONGODB_DB", "").strip()
    if not MONGODB_DB:
        path_db = urlparse(MONGODB_URI).path.strip("/")
        MONGODB_DB = path_db or "linkscrapper"

    ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
    ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

    GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
    GOOGLE_CSE_ID = os.environ.get("GOOGLE_CSE_ID", "")
    GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    # AI provider for ranking candidates: "auto" (gemini if GOOGLE_API_KEY,
    # else claude if ANTHROPIC_API_KEY, else heuristic), "gemini", "claude",
    # or "heuristic".
    AI_PROVIDER = os.environ.get("AI_PROVIDER", "auto").lower()

    SERPAPI_KEY = os.environ.get("SERPAPI_KEY", "")

    SEARCH_PROVIDER = os.environ.get("SEARCH_PROVIDER", "duckduckgo").lower()
    MAX_RESULTS_PER_SEARCH = max(1, _int(os.environ.get("MAX_RESULTS_PER_SEARCH"), 20))
    REQUEST_TIMEOUT = max(5, _int(os.environ.get("REQUEST_TIMEOUT"), 20))

    # How long to keep finished job state in memory before letting it be
    # garbage-collected. Long enough that the UI can poll the final status,
    # short enough that JOBS doesn't grow forever on a long-lived process.
    JOB_RETENTION_SECONDS = max(60, _int(os.environ.get("JOB_RETENTION_SECONDS"), 1800))
    JOBS_MAX_TRACKED = max(50, _int(os.environ.get("JOBS_MAX_TRACKED"), 500))

    BEHIND_PROXY = _bool(os.environ.get("BEHIND_PROXY"), default=True)
