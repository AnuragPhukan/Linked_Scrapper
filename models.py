from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import certifi
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument


_client: MongoClient | None = None
_db = None


def init_storage(uri: str, db_name: str):
    global _client, _db
    _client = MongoClient(uri, serverSelectionTimeoutMS=8000, tlsCAFile=certifi.where())
    _client.admin.command("ping")
    _db = _client[db_name]
    _db.users.create_index("email", unique=True)
    _db.searches.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
    _db.candidates.create_index([("search_id", ASCENDING), ("profile_url", ASCENDING)], unique=True)
    _db.candidates.create_index([("search_id", ASCENDING), ("fit_score", DESCENDING)])
    _db.candidates.create_index([("saved", ASCENDING), ("category", ASCENDING)])


def _collection(name: str):
    if _db is None:
        raise RuntimeError("MongoDB storage has not been initialized.")
    return _db[name]


def _next_id(name: str) -> int:
    doc = _collection("counters").find_one_and_update(
        {"_id": name},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return int(doc["seq"])


def _clean_doc(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if not doc:
        return None
    doc = dict(doc)
    doc.pop("_id", None)
    return doc


@dataclass
class User:
    id: int
    email: str
    password_hash: str
    created_at: datetime | None = None

    @classmethod
    def from_doc(cls, doc: dict[str, Any] | None) -> "User | None":
        doc = _clean_doc(doc)
        return cls(**doc) if doc else None


@dataclass
class Search:
    id: int
    user_id: int
    role: str
    languages: str = ""
    location: str = ""
    skills: str = ""
    seniority: str = ""
    nationality: str = ""
    raw_query: str = ""
    created_at: datetime | None = None

    @classmethod
    def from_doc(cls, doc: dict[str, Any] | None) -> "Search | None":
        doc = _clean_doc(doc)
        return cls(**doc) if doc else None

    @property
    def candidates(self) -> list["Candidate"]:
        return list_candidates(self.id)


@dataclass
class Candidate:
    id: int
    search_id: int
    profile_url: str
    name: str = ""
    headline: str = ""
    location: str = ""
    snippet: str = ""
    fit_score: int = 0
    fit_reasoning: str = ""
    languages_detected: str = ""
    seniority_estimate: str = ""
    likely_employer: str = ""
    contact_hints: str = ""
    tags: str = ""
    saved: bool = False
    category: str = "General"
    notes: str = ""
    created_at: datetime | None = None

    @classmethod
    def from_doc(cls, doc: dict[str, Any] | None) -> "Candidate | None":
        doc = _clean_doc(doc)
        return cls(**doc) if doc else None

    @property
    def search(self) -> Search | None:
        return get_search(self.search_id)

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "headline": self.headline,
            "profile_url": self.profile_url,
            "location": self.location,
            "snippet": self.snippet,
            "fit_score": self.fit_score,
            "fit_reasoning": self.fit_reasoning,
            "languages_detected": self.languages_detected,
            "seniority_estimate": self.seniority_estimate,
            "likely_employer": self.likely_employer,
            "contact_hints": self.contact_hints,
            "tags": self.tags,
            "saved": self.saved,
            "category": self.category,
            "notes": self.notes,
        }


def create_user(email: str, password_hash: str) -> User:
    doc = {
        "id": _next_id("users"),
        "email": email,
        "password_hash": password_hash,
        "created_at": datetime.utcnow(),
    }
    _collection("users").insert_one(doc)
    return User.from_doc(doc)


def count_users() -> int:
    return _collection("users").count_documents({})


def get_user(user_id: int) -> User | None:
    return User.from_doc(_collection("users").find_one({"id": int(user_id)}))


def get_user_by_email(email: str) -> User | None:
    return User.from_doc(_collection("users").find_one({"email": email}))


def create_search(**fields) -> Search:
    doc = {
        "id": _next_id("searches"),
        "created_at": datetime.utcnow(),
        "raw_query": "",
        **fields,
    }
    _collection("searches").insert_one(doc)
    return Search.from_doc(doc)


def get_search(search_id: int) -> Search | None:
    return Search.from_doc(_collection("searches").find_one({"id": int(search_id)}))


def update_search(search_id: int, **fields):
    _collection("searches").update_one({"id": int(search_id)}, {"$set": fields})


def list_recent_searches(user_id: int, limit: int = 8) -> list[Search]:
    rows = _collection("searches").find({"user_id": int(user_id)}).sort("created_at", DESCENDING).limit(limit)
    return [Search.from_doc(row) for row in rows]


def list_user_searches(user_id: int) -> list[Search]:
    rows = _collection("searches").find({"user_id": int(user_id)}).sort("created_at", DESCENDING)
    return [Search.from_doc(row) for row in rows]


def delete_search(search_id: int):
    _collection("candidates").delete_many({"search_id": int(search_id)})
    _collection("searches").delete_one({"id": int(search_id)})


def candidate_urls(search_id: int) -> set[str]:
    rows = _collection("candidates").find({"search_id": int(search_id)}, {"profile_url": 1})
    return {row["profile_url"] for row in rows}


def create_candidate(**fields) -> Candidate:
    doc = {
        "id": _next_id("candidates"),
        "created_at": datetime.utcnow(),
        "saved": False,
        "category": "General",
        "notes": "",
        **fields,
    }
    _collection("candidates").insert_one(doc)
    return Candidate.from_doc(doc)


def get_candidate(candidate_id: int) -> Candidate | None:
    return Candidate.from_doc(_collection("candidates").find_one({"id": int(candidate_id)}))


def find_candidate(search_id: int, profile_url: str) -> Candidate | None:
    return Candidate.from_doc(
        _collection("candidates").find_one({"search_id": int(search_id), "profile_url": profile_url})
    )


def update_candidate(candidate_id: int, **fields):
    _collection("candidates").update_one({"id": int(candidate_id)}, {"$set": fields})


def count_candidates(search_id: int) -> int:
    return _collection("candidates").count_documents({"search_id": int(search_id)})


def list_candidates(search_id: int) -> list[Candidate]:
    rows = (
        _collection("candidates")
        .find({"search_id": int(search_id)})
        .sort([("fit_score", DESCENDING), ("id", ASCENDING)])
    )
    return [Candidate.from_doc(row) for row in rows]


def list_saved_candidates(user_id: int) -> list[Candidate]:
    search_ids = [s.id for s in list_user_searches(user_id)]
    if not search_ids:
        return []
    rows = (
        _collection("candidates")
        .find({"search_id": {"$in": search_ids}, "saved": True})
        .sort([("category", ASCENDING), ("fit_score", DESCENDING), ("created_at", DESCENDING)])
    )
    return [Candidate.from_doc(row) for row in rows]
