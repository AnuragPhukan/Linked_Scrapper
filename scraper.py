"""
LinkedIn X-ray search via public search engines.

We do NOT log into LinkedIn or scrape behind auth — that violates ToS and gets
blocked instantly. Instead we use the standard recruiter technique: search
engines index public LinkedIn profiles, and a `site:linkedin.com/in` query
returns the public summary, headline, and location for each match.

Backends, in order of recommendation:

1. SerpAPI                — Google quality. ~$50/mo for 5k searches. SERPAPI_KEY.
2. Google CSE JSON API    — Free 100/day. GOOGLE_API_KEY + GOOGLE_CSE_ID.
3. DuckDuckGo (via ddgs)  — Free, no key. Best-effort; DDG aggressively rate-
                            limits datacenter IPs, so it may fail on Render.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, asdict
from typing import Optional
from urllib.parse import urlencode, urlparse

import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

# A neutral, identifiable user agent. LinkedIn returns og: tags to most
# crawlers; using a real-looking UA also keeps generic CDNs happy.
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)


@dataclass
class RawProfile:
    name: str
    headline: str
    profile_url: str
    location: str
    snippet: str

    def as_dict(self):
        return asdict(self)


class SearchError(Exception):
    """Raised when the chosen backend cannot return results."""


def build_query(
    role: str,
    languages: Optional[str] = None,
    location: Optional[str] = None,
    skills: Optional[str] = None,
    seniority: Optional[str] = None,
    nationality: Optional[str] = None,
) -> str:
    """Compose an X-ray search query targeting public LinkedIn profiles."""
    parts = ['site:linkedin.com/in']
    if role:
        parts.append(f'"{role.strip()}"')
    if seniority:
        parts.append(f'"{seniority.strip()}"')
    if languages:
        for lang in [l.strip() for l in languages.split(",") if l.strip()]:
            parts.append(f'"{lang}"')
    if location:
        parts.append(f'"{location.strip()}"')
    if nationality:
        parts.append(f'"{nationality.strip()}"')
    if skills:
        for s in [x.strip() for x in skills.split(",") if x.strip()]:
            parts.append(f'"{s}"')
    return " ".join(parts)


# -------------------- DuckDuckGo (via ddgs) --------------------

# Map of free-text location/nationality hints to DDG region codes. Keeps
# results anchored to the right country instead of drifting to US results.
_DDG_REGION_HINTS = {
    "japan": "jp-jp", "tokyo": "jp-jp", "osaka": "jp-jp", "kyoto": "jp-jp", "yokohama": "jp-jp",
    "korea": "kr-kr", "seoul": "kr-kr",
    "singapore": "sg-en",
    "hong kong": "hk-tzh",
    "china": "cn-zh", "beijing": "cn-zh", "shanghai": "cn-zh",
    "india": "in-en", "bengaluru": "in-en", "bangalore": "in-en", "mumbai": "in-en", "delhi": "in-en",
    "germany": "de-de", "berlin": "de-de", "munich": "de-de",
    "france": "fr-fr", "paris": "fr-fr",
    "spain": "es-es", "madrid": "es-es", "barcelona": "es-es",
    "united kingdom": "uk-en", "london": "uk-en",
    "canada": "ca-en", "toronto": "ca-en",
    "australia": "au-en", "sydney": "au-en", "melbourne": "au-en",
}


def ddg_region_for(*hints: str) -> str | None:
    """Pick a DDG region code from a free-text location/nationality."""
    for hint in hints:
        if not hint:
            continue
        h = hint.lower()
        for key, region in _DDG_REGION_HINTS.items():
            if key in h:
                return region
    return None


# Backwards-compatible alias used elsewhere in the codebase.
_ddg_region_for = ddg_region_for


def _humanize_ddg_error(exc: Exception) -> str:
    msg = str(exc) or exc.__class__.__name__
    lowered = msg.lower()
    if (
        "ratelimit" in lowered or "rate limit" in lowered
        or "rate-limit" in lowered or "429" in lowered or "202" in lowered
    ):
        return (
            "DuckDuckGo is rate-limiting our queries. Wait a minute and try "
            "again, or set GOOGLE_API_KEY + GOOGLE_CSE_ID and switch SEARCH_PROVIDER=google."
        )
    if "timed out" in lowered or "timeout" in lowered:
        return (
            "DuckDuckGo timed out. The free DDG endpoint is flaky from datacenter IPs — "
            "retry in a few seconds or switch to Google CSE / SerpAPI."
        )
    # primp (DDGS's HTTP client) returns Rust-style errors like
    # "error sending request for url (https://html.duckduckgo.com/html/)"
    # when DDG closes the TLS connection or returns 5xx/captcha pages.
    if (
        "error sending request" in lowered
        or "html.duckduckgo.com" in lowered
        or "no results" in lowered
        or "connection" in lowered or "network" in lowered or "dns" in lowered
        or "tls" in lowered or "ssl" in lowered or "eof" in lowered
    ):
        return (
            "DuckDuckGo refused our request (it does this from cloud IPs and during "
            "high traffic). Wait ~30 seconds and click 'Find more candidates' again, "
            "or switch to Google CSE: in your .env set "
            "SEARCH_PROVIDER=google with GOOGLE_API_KEY and GOOGLE_CSE_ID."
        )
    return f"DuckDuckGo search failed: {msg}"


def _ddg_query_once(query: str, text_kwargs: dict) -> list[dict]:
    """One DDGS round-trip. Imports lazily so a missing dep is a clear error."""
    try:
        from ddgs import DDGS
    except ImportError as e:
        raise SearchError(f"ddgs not installed: {e}") from e
    with DDGS() as ddg:
        return list(ddg.text(query, **text_kwargs))


def search_duckduckgo(
    query: str,
    max_results: int = 20,
    region: str | None = None,
    page: int = 1,
    retries: int = 1,
) -> list[RawProfile]:
    if not query or not query.strip():
        return []
    text_kwargs: dict = {
        "max_results": max(max_results * 3, 50),
        "page": max(1, int(page or 1)),
    }
    if region:
        text_kwargs["region"] = region

    raw_items: list[dict] = []
    last_error: Exception | None = None
    delays = [0.0, 1.0]
    for attempt in range(max(1, retries + 1)):
        if attempt:
            time.sleep(delays[min(attempt, len(delays) - 1)])
        try:
            raw_items = _ddg_query_once(query, text_kwargs)
            last_error = None
            break
        except SearchError:
            raise
        except Exception as e:
            last_error = e
            log.info("DDG attempt %s failed: %s", attempt + 1, e)
            continue

    if last_error is not None and not raw_items:
        log.warning("DuckDuckGo search failed after retries: %s", last_error)
        raise SearchError(_humanize_ddg_error(last_error)) from last_error

    results: list[RawProfile] = []
    seen: set[str] = set()
    for item in raw_items:
        href = item.get("href") or item.get("url") or ""
        if "linkedin.com/in/" not in href:
            continue
        clean = _clean_profile_url(href)
        if not clean or clean in seen:
            continue
        seen.add(clean)
        title = item.get("title", "") or ""
        snippet = item.get("body", "") or item.get("snippet", "") or ""
        name, headline = _split_title(title)
        results.append(
            RawProfile(
                name=name,
                headline=headline,
                profile_url=clean,
                location=_extract_location(snippet),
                snippet=snippet,
            )
        )
        if len(results) >= max_results:
            break
    return results


# -------------------- Public LinkedIn profile URL scraping --------------------

_URL_RE = re.compile(r"https?://[^\s<>()\"']+")
_MAX_PASTED_TEXT = 200_000  # ~200 KB of pasted URLs is more than anyone needs.
_MAX_PROFILE_URLS = 200


def extract_linkedin_profile_urls(text: str) -> list[str]:
    """Extract and normalize public LinkedIn profile URLs from pasted text.

    Caps both input length and the returned list so a hostile or accidental
    paste of a huge document can't fan out into thousands of network requests.
    """
    if not text:
        return []
    text = text[:_MAX_PASTED_TEXT]
    urls: list[str] = []
    seen: set[str] = set()
    for raw_url in _URL_RE.findall(text):
        if "linkedin.com/in/" not in raw_url:
            continue
        clean = _clean_profile_url(raw_url.rstrip(".,;]})"))
        if not clean or clean in seen:
            continue
        seen.add(clean)
        urls.append(clean)
        if len(urls) >= _MAX_PROFILE_URLS:
            break
    return urls


def scrape_public_linkedin_profiles(urls: list[str], timeout: int = 20) -> list[RawProfile]:
    """Fetch public LinkedIn profile metadata without login, cookies, or bypassing blocks."""
    profiles: list[RawProfile] = []
    seen = set()
    for url in urls[:_MAX_PROFILE_URLS]:
        clean = _clean_profile_url(url)
        if not clean or clean in seen:
            continue
        seen.add(clean)
        profiles.append(scrape_public_linkedin_profile(clean, timeout=timeout))
    return profiles


def scrape_public_linkedin_profile(url: str, timeout: int = 20) -> RawProfile:
    clean = _clean_profile_url(url)
    name = ""
    headline = ""
    snippet = ""
    location = ""
    try:
        response = requests.get(
            clean,
            timeout=timeout,
            headers={
                "User-Agent": _USER_AGENT,
                "Accept-Language": "en;q=0.9",
            },
            allow_redirects=True,
        )
        if response.status_code == 200 and response.text:
            soup = BeautifulSoup(response.text, "lxml")
            title_tag = soup.title.string if soup.title and soup.title.string else ""
            title = _meta_content(soup, "og:title") or title_tag
            description = _meta_content(soup, "og:description") or _meta_content(soup, "description")
            name, headline = _split_title(title or "")
            snippet = _clean_text(description or "")
            location = _extract_location(snippet)
        else:
            log.info("LinkedIn meta fetch returned HTTP %s for %s", response.status_code, clean)
    except requests.RequestException as e:
        log.info("LinkedIn meta fetch failed for %s: %s", clean, e)

    if not name:
        name = _name_from_profile_url(clean)
    if not snippet:
        snippet = (
            "Public LinkedIn profile URL imported directly. "
            "LinkedIn did not expose public page metadata."
        )
    return RawProfile(
        name=name,
        headline=headline,
        profile_url=clean,
        location=location,
        snippet=snippet,
    )


# -------------------- SerpAPI (Google) --------------------

def search_serpapi(
    query: str,
    api_key: str,
    timeout: int = 20,
    max_results: int = 20,
    start_offset: int = 0,
) -> list[RawProfile]:
    if not api_key:
        raise SearchError("SERPAPI_KEY is required for the serpapi backend.")
    results: list[RawProfile] = []
    seen = set()
    per_page = 10
    pages = (max_results + per_page - 1) // per_page
    for page in range(pages):
        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "num": per_page,
            "start": start_offset + page * per_page,
            "hl": "en",
        }
        url = "https://serpapi.com/search.json?" + urlencode(params)
        try:
            r = requests.get(url, timeout=timeout)
        except requests.RequestException as e:
            raise SearchError(f"SerpAPI request failed: {e}")
        if r.status_code != 200:
            raise SearchError(f"SerpAPI returned HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        if data.get("error"):
            raise SearchError(f"SerpAPI error: {data['error']}")
        for item in data.get("organic_results", []):
            link = item.get("link", "")
            if "linkedin.com/in/" not in link:
                continue
            clean = _clean_profile_url(link)
            if clean in seen:
                continue
            seen.add(clean)
            title = item.get("title", "")
            snippet = item.get("snippet", "") or ""
            name, headline = _split_title(title)
            results.append(
                RawProfile(
                    name=name,
                    headline=headline,
                    profile_url=clean,
                    location=_extract_location(snippet),
                    snippet=snippet,
                )
            )
            if len(results) >= max_results:
                break
        if len(results) >= max_results:
            break
    return results


# -------------------- Google Custom Search JSON API --------------------

def search_google_cse(
    query: str,
    api_key: str,
    cse_id: str,
    timeout: int = 20,
    max_results: int = 20,
    start_offset: int = 0,
) -> list[RawProfile]:
    if not api_key or not cse_id:
        raise SearchError(
            "GOOGLE_API_KEY and GOOGLE_CSE_ID are required for the google backend."
        )
    results: list[RawProfile] = []
    seen = set()
    per_page = 10
    pages = (max_results + per_page - 1) // per_page
    for page in range(pages):
        # Google CSE is 1-indexed; start must be in [1, 91] (max 100 results).
        start = start_offset + page * per_page + 1
        if start > 91:
            break
        params = {
            "key": api_key,
            "cx": cse_id,
            "q": query,
            "num": min(per_page, max(1, max_results - len(results))),
            "start": start,
        }
        try:
            r = requests.get(
                "https://www.googleapis.com/customsearch/v1",
                params=params,
                timeout=timeout,
            )
        except requests.RequestException as e:
            raise SearchError(f"Google CSE request failed: {e}")
        if r.status_code != 200:
            try:
                err = r.json().get("error", {}).get("message", r.text[:200])
            except Exception:
                err = r.text[:200]
            raise SearchError(f"Google CSE HTTP {r.status_code}: {err}")
        data = r.json()
        for item in data.get("items", []) or []:
            link = item.get("link", "")
            if "linkedin.com/in/" not in link:
                continue
            clean = _clean_profile_url(link)
            if clean in seen:
                continue
            seen.add(clean)
            title = item.get("title", "")
            snippet = item.get("snippet", "") or ""
            name, headline = _split_title(title)
            results.append(
                RawProfile(
                    name=name,
                    headline=headline,
                    profile_url=clean,
                    location=_extract_location(snippet),
                    snippet=snippet,
                )
            )
            if len(results) >= max_results:
                break
        if len(results) >= max_results or not data.get("items"):
            break
    return results


# -------------------- helpers --------------------

_TITLE_SPLIT = re.compile(r"\s+[-–|]\s+")


def _split_title(title: str) -> tuple[str, str]:
    """LinkedIn page titles look like: 'Jane Doe - Senior Data Engineer - Acme | LinkedIn'."""
    cleaned = re.sub(r"\s*\|\s*LinkedIn.*$", "", title).strip()
    parts = _TITLE_SPLIT.split(cleaned)
    if len(parts) >= 2:
        return parts[0].strip(), " - ".join(p.strip() for p in parts[1:])
    return cleaned, ""


_LOCATION_HINTS = [
    "Tokyo", "Osaka", "Kyoto", "Yokohama", "Japan",
    "Singapore", "Hong Kong", "Seoul", "Korea",
    "London", "United Kingdom", "Berlin", "Germany", "Paris", "France",
    "New York", "San Francisco", "Bay Area", "Seattle", "Boston",
    "Bengaluru", "Bangalore", "Mumbai", "Delhi", "India",
    "Sydney", "Melbourne", "Australia",
    "Toronto", "Vancouver", "Canada",
    "Remote",
]


def _extract_location(text: str) -> str:
    if not text:
        return ""
    for hint in _LOCATION_HINTS:
        if hint.lower() in text.lower():
            return hint
    m = re.search(r"(?:Location|Based in|Lives in)[:\s]+([A-Z][A-Za-z ,]+)", text)
    if m:
        return m.group(1).strip()
    return ""


def _meta_content(soup: BeautifulSoup, key: str) -> str:
    selectors = [
        {"property": key},
        {"name": key},
    ]
    for attrs in selectors:
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return str(tag["content"]).strip()
    return ""


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _name_from_profile_url(url: str) -> str:
    try:
        slug = urlparse(url).path.strip("/").split("/")[-1]
    except Exception:
        slug = ""
    if not slug:
        return "LinkedIn profile"
    slug = re.sub(r"[-_]+", " ", slug)
    slug = re.sub(r"\b\d+\b", "", slug)
    return " ".join(part.capitalize() for part in slug.split()) or "LinkedIn profile"


def _clean_profile_url(url: str) -> str:
    """Strip tracking params/fragments from a LinkedIn profile URL.

    Returns the canonical `https://www.linkedin.com/in/<slug>` form, or an
    empty string if the URL is unparseable / not a LinkedIn /in/ profile.
    """
    if not url:
        return ""
    try:
        p = urlparse(url.strip())
        if p.scheme not in ("http", "https"):
            return ""
        host = (p.netloc or "").lower()
        if not host.endswith("linkedin.com"):
            return ""
        m = re.match(r"^(/in/[^/?#]+)/?", p.path or "")
        if not m:
            return ""
        slug_path = m.group(1).lower()
        return f"https://www.linkedin.com{slug_path}"
    except Exception:
        return ""


def resolve_provider(
    provider: str,
    serpapi_key: str = "",
    google_api_key: str = "",
    google_cse_id: str = "",
) -> str:
    p = (provider or "auto").lower()
    if p != "auto":
        return p
    if serpapi_key:
        return "serpapi"
    if google_api_key and google_cse_id:
        return "google"
    return "duckduckgo"


def search(
    query: str,
    provider: str = "auto",
    serpapi_key: str = "",
    google_api_key: str = "",
    google_cse_id: str = "",
    timeout: int = 20,
    max_results: int = 20,
    start_offset: int = 0,
    region: str | None = None,
) -> list[RawProfile]:
    p = resolve_provider(provider, serpapi_key, google_api_key, google_cse_id)
    if p == "serpapi":
        return search_serpapi(
            query, serpapi_key,
            timeout=timeout, max_results=max_results, start_offset=start_offset,
        )
    if p == "google":
        return search_google_cse(
            query, google_api_key, google_cse_id,
            timeout=timeout, max_results=max_results, start_offset=start_offset,
        )
    # DDG paginates by integer page (1-indexed); ~10 results per page.
    ddg_page = max(1, (start_offset // 10) + 1) if start_offset else 1
    return search_duckduckgo(
        query, max_results=max_results, region=region, page=ddg_page,
    )
