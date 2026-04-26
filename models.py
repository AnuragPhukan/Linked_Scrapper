from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import certifi
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument
from pymongo.errors import PyMongoError


log = logging.getLogger(__name__)

_client: MongoClient | None = None
_db = None


class StorageError(RuntimeError):
    """Raised when MongoDB cannot be reached or initialised."""


def _utcnow() -> datetime:
    # Timezone-aware UTC. _utcnow() is deprecated and naive — using
    # tz-aware values keeps Mongo round-trips consistent.
    return datetime.now(timezone.utc)


def init_storage(uri: str, db_name: str):
    global _client, _db
    try:
        _client = MongoClient(uri, serverSelectionTimeoutMS=8000, tlsCAFile=certifi.where())
        _client.admin.command("ping")
    except PyMongoError as e:
        log.error("MongoDB connection failed: %s", e)
        raise StorageError(
            "Could not connect to MongoDB. Check MONGODB_URI in your .env "
            "(make sure the password is URL-encoded and your IP is allow-listed "
            f"in Atlas). Underlying error: {e}"
        ) from e
    _db = _client[db_name]
    try:
        _db.users.create_index("email", unique=True)
        _db.searches.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
        _db.candidates.create_index(
            [("search_id", ASCENDING), ("profile_url", ASCENDING)], unique=True
        )
        _db.candidates.create_index([("search_id", ASCENDING), ("fit_score", DESCENDING)])
        _db.candidates.create_index([("saved", ASCENDING), ("category", ASCENDING)])
    except PyMongoError as e:
        log.warning("Failed to ensure Mongo indexes (continuing): %s", e)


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
    active_batch: int = 1
    # 1-indexed page cursor for the search-engine backend. Each "Find more"
    # click increments this so the next click fetches the next page.
    page_cursor: int = 1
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
    batch: int = 1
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
            "batch": self.batch,
            "saved": self.saved,
            "category": self.category,
            "notes": self.notes,
        }


def create_user(email: str, password_hash: str) -> User:
    doc = {
        "id": _next_id("users"),
        "email": email,
        "password_hash": password_hash,
        "created_at": _utcnow(),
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
        "created_at": _utcnow(),
        "raw_query": "",
        "active_batch": 1,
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


def candidate_urls_for_user(user_id: int) -> set[str]:
    search_ids = [s.id for s in list_user_searches(user_id)]
    if not search_ids:
        return set()
    rows = _collection("candidates").find(
        {"search_id": {"$in": search_ids}},
        {"profile_url": 1},
    )
    return {row["profile_url"] for row in rows}


def create_candidate(**fields) -> Candidate:
    doc = {
        "id": _next_id("candidates"),
        "created_at": _utcnow(),
        "batch": 1,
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


def candidate_counts_for_searches(search_ids: list[int]) -> dict[int, int]:
    """Aggregate-count candidates for many searches in one round trip."""
    if not search_ids:
        return {}
    pipeline = [
        {"$match": {"search_id": {"$in": [int(s) for s in search_ids]}}},
        {"$group": {"_id": "$search_id", "n": {"$sum": 1}}},
    ]
    return {int(row["_id"]): int(row["n"]) for row in _collection("candidates").aggregate(pipeline)}


def count_candidates(search_id: int, batch: int | None = None) -> int:
    query = {"search_id": int(search_id)}
    if batch is not None:
        if int(batch) == 1:
            query["$or"] = [{"batch": 1}, {"batch": {"$exists": False}}]
        else:
            query["batch"] = int(batch)
    return _collection("candidates").count_documents(query)


def list_candidates(search_id: int, batch: int | None = None) -> list[Candidate]:
    query = {"search_id": int(search_id)}
    if batch is not None:
        if int(batch) == 1:
            query["$or"] = [{"batch": 1}, {"batch": {"$exists": False}}]
        else:
            query["batch"] = int(batch)
    rows = (
        _collection("candidates")
        .find(query)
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
