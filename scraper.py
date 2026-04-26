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

import re
from dataclasses import dataclass, asdict
from typing import Optional
from urllib.parse import urlencode, urlparse

import requests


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

def search_duckduckgo(query: str, max_results: int = 20) -> list[RawProfile]:
    try:
        from ddgs import DDGS
    except ImportError as e:
        raise SearchError(f"ddgs not installed: {e}")
    results: list[RawProfile] = []
    seen = set()
    try:
        with DDGS() as ddg:
            for item in ddg.text(query, max_results=max_results * 2):
                href = item.get("href") or item.get("url") or ""
                if "linkedin.com/in/" not in href:
                    continue
                clean = _clean_profile_url(href)
                if clean in seen:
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
    except Exception as e:
        raise SearchError(f"DuckDuckGo search failed: {e}")
    return results


# -------------------- SerpAPI (Google) --------------------

def search_serpapi(
    query: str, api_key: str, timeout: int = 20, max_results: int = 20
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
            "start": page * per_page,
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
        params = {
            "key": api_key,
            "cx": cse_id,
            "q": query,
            "num": min(per_page, max_results - len(results)),
            "start": page * per_page + 1,  # Google is 1-indexed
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


def _clean_profile_url(url: str) -> str:
    """Strip tracking params and fragments from a LinkedIn profile URL."""
    try:
        p = urlparse(url)
        path = p.path
        m = re.match(r"^(/in/[^/]+)/?", path)
        if m:
            path = m.group(1)
        return f"https://{p.netloc}{path}"
    except Exception:
        return url


def search(
    query: str,
    provider: str = "duckduckgo",
    serpapi_key: str = "",
    google_api_key: str = "",
    google_cse_id: str = "",
    timeout: int = 20,
    max_results: int = 20,
) -> list[RawProfile]:
    provider = (provider or "duckduckgo").lower()
    if provider == "serpapi":
        return search_serpapi(query, serpapi_key, timeout=timeout, max_results=max_results)
    if provider == "google":
        return search_google_cse(
            query, google_api_key, google_cse_id, timeout=timeout, max_results=max_results
        )
    return search_duckduckgo(query, max_results=max_results)
