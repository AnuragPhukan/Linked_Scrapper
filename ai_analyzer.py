"""
Claude-powered candidate analysis.

Given the search criteria and a raw profile snippet from a search engine, we
ask Claude to estimate fit, detect spoken languages, infer seniority, and
surface any contact hints embedded in the snippet (rare but it happens).

If no API key is configured we fall back to a deterministic heuristic so the
app stays functional without a billed API.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

import requests


@dataclass
class Analysis:
    fit_score: int
    fit_reasoning: str
    languages: list[str]
    seniority: str
    likely_employer: str
    contact_hints: str
    tags: list[str]

    def to_storage(self) -> dict:
        return {
            "fit_score": int(self.fit_score),
            "fit_reasoning": self.fit_reasoning,
            "languages_detected": ", ".join(self.languages),
            "seniority_estimate": self.seniority,
            "likely_employer": self.likely_employer,
            "contact_hints": self.contact_hints,
            "tags": ", ".join(self.tags),
        }


SYSTEM_PROMPT = """You are an expert technical recruiter. You evaluate LinkedIn profile
search snippets against a target role and return strict JSON.

For each candidate snippet, return a JSON object with these keys:
- fit_score: integer 0-100 (how well they match the target role + criteria)
- fit_reasoning: 1-2 sentences explaining the score, citing evidence from the snippet
- languages: array of human languages they likely speak, inferred from name, location, headline, or explicit mention. Be conservative — only include a language if there is real signal.
- seniority: one of "Intern", "Junior", "Mid", "Senior", "Lead", "Manager", "Director", "VP", "Executive", or "Unknown"
- likely_employer: best guess at current employer from the headline, or "" if unclear
- contact_hints: any email, phone, website, or handle visible in the snippet. "" if none.
- tags: 3-6 short skill or domain tags relevant to the target role

Output ONLY the JSON object — no prose, no code fences."""


def _heuristic_languages(name: str, location: str, snippet: str) -> list[str]:
    languages = set()
    text = f"{name} {location} {snippet}".lower()
    if any(k in text for k in ["japan", "tokyo", "osaka", "kyoto", "yokohama", "日本", "東京"]):
        languages.add("Japanese")
    if any(k in text for k in ["korea", "seoul", "한국"]):
        languages.add("Korean")
    if any(k in text for k in ["china", "beijing", "shanghai", "中国"]):
        languages.add("Mandarin")
    if any(k in text for k in ["france", "paris", "lyon"]):
        languages.add("French")
    if any(k in text for k in ["germany", "berlin", "munich", "deutschland"]):
        languages.add("German")
    if any(k in text for k in ["spain", "madrid", "barcelona", "españa"]):
        languages.add("Spanish")
    # English is very common — assume it if profile is in English
    languages.add("English")
    return sorted(languages)


def _split_terms(value: str) -> list[str]:
    return [term.strip().lower() for term in re.split(r"[,/;]+", value or "") if term.strip()]


def _heuristic_score(
    role: str,
    languages_wanted: str,
    target_location: str,
    skills: str,
    seniority_wanted: str,
    name: str,
    candidate_location: str,
    snippet: str,
    headline: str,
) -> tuple[int, str]:
    text = f"{name} {headline} {candidate_location} {snippet}".lower()
    score = 20
    reasons = []
    role_tokens = [t for t in re.split(r"\W+", role.lower()) if len(t) > 2]
    matched_role = sum(1 for t in role_tokens if t in text)
    if role_tokens:
        score += int(30 * matched_role / len(role_tokens))
        if matched_role:
            reasons.append(f"matched {matched_role}/{len(role_tokens)} role keywords")
    if skills:
        skill_tokens = _split_terms(skills)
        matched_skills = sum(1 for s in skill_tokens if s in text)
        if skill_tokens:
            score += int(25 * matched_skills / len(skill_tokens))
            if matched_skills:
                reasons.append(f"matched {matched_skills}/{len(skill_tokens)} skills")

    if seniority_wanted:
        seniority = _guess_seniority(headline)
        wanted = seniority_wanted.strip().lower()
        if seniority.lower() == wanted or wanted in text:
            score += 10
            reasons.append(f"matched {seniority_wanted} seniority")

    language_terms = _split_terms(languages_wanted)
    if language_terms:
        detected_languages = [lang.lower() for lang in _heuristic_languages(name, candidate_location, snippet)]
        matched_languages = sum(1 for lang in language_terms if lang in detected_languages or lang in text)
        score += int(10 * matched_languages / len(language_terms))
        if matched_languages:
            reasons.append(f"matched {matched_languages}/{len(language_terms)} desired languages")

    location_terms = [t for t in re.split(r"\W+", target_location.lower()) if len(t) > 2]
    if location_terms:
        matched_location = sum(1 for term in location_terms if term in text)
        score += int(10 * matched_location / len(location_terms))
        if matched_location:
            reasons.append(f"matched target location signal")

    sparse_public_profile = (
        "did not expose public page metadata" in snippet.lower()
        or (not headline.strip() and len(snippet.strip()) < 80)
    )
    if sparse_public_profile:
        score = min(score, 45)
        reasons.append("limited public LinkedIn metadata")

    score = max(0, min(100, score))
    if not reasons:
        reasons.append("limited signal in snippet")
    return score, "; ".join(reasons).capitalize()


def _extract_contacts(text: str) -> str:
    if not text:
        return ""
    found = []
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    if email:
        found.append(email.group(0))
    phone = re.search(r"\+?\d[\d\s\-()]{8,}\d", text)
    if phone:
        found.append(phone.group(0))
    return " | ".join(found)


def heuristic_analyze(
    role: str,
    languages_wanted: str,
    target_location: str,
    skills: str,
    seniority_wanted: str,
    name: str,
    headline: str,
    location: str,
    snippet: str,
) -> Analysis:
    score, reasoning = _heuristic_score(
        role,
        languages_wanted,
        target_location,
        skills,
        seniority_wanted,
        name,
        location,
        snippet,
        headline,
    )
    return Analysis(
        fit_score=score,
        fit_reasoning=reasoning,
        languages=_heuristic_languages(name, location, snippet),
        seniority=_guess_seniority(headline),
        likely_employer=_guess_employer(headline),
        contact_hints=_extract_contacts(snippet),
        tags=_guess_tags(headline, snippet),
    )


def _guess_seniority(headline: str) -> str:
    h = headline.lower()
    for kw, label in [
        ("intern", "Intern"),
        ("junior", "Junior"),
        ("senior", "Senior"),
        ("staff", "Senior"),
        ("principal", "Lead"),
        ("lead", "Lead"),
        ("head of", "Director"),
        ("director", "Director"),
        ("vp ", "VP"),
        ("vice president", "VP"),
        ("cto", "Executive"),
        ("ceo", "Executive"),
        ("manager", "Manager"),
    ]:
        if kw in h:
            return label
    return "Mid" if headline else "Unknown"


def _guess_employer(headline: str) -> str:
    if not headline:
        return ""
    parts = re.split(r"\s+(?:at|@)\s+", headline)
    if len(parts) >= 2:
        return parts[-1].split(" - ")[0].strip()
    parts2 = headline.split(" - ")
    if len(parts2) >= 2:
        return parts2[-1].strip()
    return ""


def _guess_tags(headline: str, snippet: str) -> list[str]:
    text = f"{headline} {snippet}".lower()
    candidates = [
        "python", "javascript", "typescript", "react", "node", "go", "rust",
        "java", "kotlin", "swift", "ios", "android", "ml", "ai", "llm",
        "data", "sql", "aws", "gcp", "azure", "kubernetes", "docker",
        "frontend", "backend", "fullstack", "devops", "security", "fintech",
        "design", "product", "marketing", "sales", "recruiting",
    ]
    return [c for c in candidates if c in text][:6]


def _build_user_prompt(
    role: str,
    languages_wanted: str,
    target_location: str,
    skills: str,
    seniority_wanted: str,
    name: str,
    headline: str,
    location: str,
    snippet: str,
) -> str:
    return f"""TARGET ROLE: {role}
DESIRED LANGUAGES: {languages_wanted or '(any)'}
DESIRED LOCATION: {target_location or '(any)'}
DESIRED SKILLS: {skills or '(any)'}
DESIRED SENIORITY: {seniority_wanted or '(any)'}

CANDIDATE
Name: {name}
Headline: {headline}
Location: {location}
Search snippet: {snippet}

Return strict JSON only."""


def _parse_analysis_json(text: str, fallback_snippet: str) -> Optional[Analysis]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    # Models occasionally wrap in extra prose; grab the first {...} block.
    if not text.startswith("{"):
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            text = m.group(0)
    try:
        data = json.loads(text)
    except Exception:
        return None
    return Analysis(
        fit_score=int(data.get("fit_score", 0)),
        fit_reasoning=str(data.get("fit_reasoning", "")),
        languages=list(data.get("languages", []) or []),
        seniority=str(data.get("seniority", "Unknown")),
        likely_employer=str(data.get("likely_employer", "")),
        contact_hints=str(data.get("contact_hints", "")) or _extract_contacts(fallback_snippet),
        tags=list(data.get("tags", []) or []),
    )


def gemini_analyze(
    api_key: str,
    model: str,
    role: str,
    languages_wanted: str,
    target_location: str,
    skills: str,
    seniority_wanted: str,
    name: str,
    headline: str,
    location: str,
    snippet: str,
) -> Optional[Analysis]:
    """Call Gemini via the public REST endpoint. Uses the free AI Studio tier."""
    if not api_key:
        return None
    user_msg = _build_user_prompt(
        role, languages_wanted, target_location, skills, seniority_wanted,
        name, headline, location, snippet,
    )
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 600,
            "responseMimeType": "application/json",
        },
    }
    try:
        r = requests.post(url, json=payload, timeout=30)
        if r.status_code != 200:
            return None
        data = r.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        return _parse_analysis_json(text, snippet)
    except Exception:
        return None


def claude_analyze(
    api_key: str,
    model: str,
    role: str,
    languages_wanted: str,
    target_location: str,
    skills: str,
    seniority_wanted: str,
    name: str,
    headline: str,
    location: str,
    snippet: str,
) -> Optional[Analysis]:
    """Call Claude to analyze a single candidate. Returns None on failure."""
    try:
        from anthropic import Anthropic
    except ImportError:
        return None

    client = Anthropic(api_key=api_key)
    user_msg = _build_user_prompt(
        role, languages_wanted, target_location, skills, seniority_wanted,
        name, headline, location, snippet,
    )
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return _parse_analysis_json(text, snippet)
    except Exception:
        return None


def _resolve_provider(provider: str, google_api_key: str, anthropic_api_key: str) -> str:
    p = (provider or "auto").lower()
    if p == "auto":
        if google_api_key:
            return "gemini"
        if anthropic_api_key:
            return "claude"
        return "heuristic"
    return p


def analyze(
    *,
    provider: str = "auto",
    google_api_key: str = "",
    gemini_model: str = "gemini-2.5-flash",
    anthropic_api_key: str = "",
    anthropic_model: str = "claude-haiku-4-5-20251001",
    role: str,
    languages_wanted: str,
    target_location: str,
    skills: str,
    seniority_wanted: str,
    name: str,
    headline: str,
    location: str,
    snippet: str,
) -> Analysis:
    chosen = _resolve_provider(provider, google_api_key, anthropic_api_key)
    if chosen == "gemini" and google_api_key:
        result = gemini_analyze(
            google_api_key, gemini_model, role, languages_wanted, target_location, skills,
            seniority_wanted, name, headline, location, snippet,
        )
        if result is not None:
            return result
    elif chosen == "claude" and anthropic_api_key:
        result = claude_analyze(
            anthropic_api_key, anthropic_model, role, languages_wanted, target_location, skills,
            seniority_wanted, name, headline, location, snippet,
        )
        if result is not None:
            return result
    return heuristic_analyze(
        role,
        languages_wanted,
        target_location,
        skills,
        seniority_wanted,
        name,
        headline,
        location,
        snippet,
    )
