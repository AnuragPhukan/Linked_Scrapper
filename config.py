from dotenv import load_dotenv
import os
from urllib.parse import urlparse

load_dotenv()


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-change-me")

    MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/linkscrapper")
    MONGODB_DB = os.environ.get("MONGODB_DB", "")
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
    MAX_RESULTS_PER_SEARCH = int(os.environ.get("MAX_RESULTS_PER_SEARCH", "20"))
    REQUEST_TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT", "20"))
