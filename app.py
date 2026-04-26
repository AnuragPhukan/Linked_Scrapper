import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import wraps
from io import BytesIO
from urllib.parse import urlparse

from flask import (
    Flask, abort, flash, g, jsonify, redirect, render_template, request,
    send_file, session, url_for,
)
from pymongo.errors import DuplicateKeyError, PyMongoError
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

import ai_analyzer
import scraper
from config import Config
from models import (
    Candidate,
    Search,
    StorageError,
    User,
    candidate_counts_for_searches,
    candidate_urls,
    candidate_urls_for_user,
    count_candidates,
    create_candidate,
    create_search,
    create_user,
    delete_search as delete_search_record,
    find_candidate,
    get_candidate,
    get_search,
    get_user,
    get_user_by_email,
    init_storage,
    list_candidates,
    list_recent_searches,
    list_saved_candidates,
    list_user_searches,
    update_candidate,
    update_search,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("linkscrapper")


app = Flask(__name__)
app.config.from_object(Config)

if app.config.get("BEHIND_PROXY"):
    # Render and similar PaaS sit behind a TLS-terminating proxy. Trust the
    # X-Forwarded-* headers it sets so url_for(_external=True), request.is_secure
    # and the Secure cookie flag work correctly.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

try:
    init_storage(app.config["MONGODB_URI"], app.config["MONGODB_DB"])
except StorageError as e:
    log.error("Storage init failed: %s", e)
    raise


# In-memory job tracker. Single-worker process only — see _gc_jobs() below.
JOBS: dict[int, dict] = {}
JOB_LOCK = threading.Lock()
_ACTIVE_STATUSES = {"queued", "searching", "analyzing"}


def _now_ts() -> float:
    return time.time()


def _gc_jobs_locked():
    """Drop jobs that finished long enough ago. Caller must hold JOB_LOCK."""
    retention = app.config["JOB_RETENTION_SECONDS"]
    max_tracked = app.config["JOBS_MAX_TRACKED"]
    cutoff = _now_ts() - retention
    stale = [
        sid for sid, j in JOBS.items()
        if j.get("status") not in _ACTIVE_STATUSES and (j.get("finished_at") or 0) < cutoff
    ]
    for sid in stale:
        JOBS.pop(sid, None)
    if len(JOBS) > max_tracked:
        # Hard cap: drop oldest finished entries until we're under the limit.
        finished = sorted(
            (sid for sid, j in JOBS.items() if j.get("status") not in _ACTIVE_STATUSES),
            key=lambda sid: JOBS[sid].get("finished_at") or 0,
        )
        for sid in finished:
            if len(JOBS) <= max_tracked:
                break
            JOBS.pop(sid, None)


def _set_job(search_id: int, **kwargs):
    with JOB_LOCK:
        _gc_jobs_locked()
        JOBS.setdefault(search_id, {"status": "queued", "progress": 0, "total": 0, "message": ""})
        JOBS[search_id].update(kwargs)
        if kwargs.get("status") in {"done", "error"}:
            JOBS[search_id]["finished_at"] = _now_ts()


def _get_job(search_id: int) -> dict:
    with JOB_LOCK:
        return dict(JOBS.get(search_id, {"status": "unknown", "progress": 0, "total": 0}))


def _start_job_atomic(search_id: int, **kwargs) -> bool:
    """Reserve a job slot atomically.

    Returns False if a job is already active for this search_id, otherwise
    inserts the queued state in the same lock acquisition that checked. This
    is what protects against double-click / double-submit races.
    """
    with JOB_LOCK:
        _gc_jobs_locked()
        existing = JOBS.get(search_id)
        if existing and existing.get("status") in _ACTIVE_STATUSES:
            return False
        JOBS[search_id] = {
            "status": "queued", "progress": 0, "total": 0, "message": "",
            **kwargs,
        }
        return True


def _is_active_job(search_id: int) -> bool:
    return _get_job(search_id).get("status") in _ACTIVE_STATUSES


# ------------- auth helpers -------------

def current_user() -> User | None:
    """Return the logged-in user, cached on `flask.g` for the request lifetime.

    Without this cache, every request reads the user record 2-3 times
    (login_required, the @context_processor, and any handler that calls it).
    """
    if not hasattr(g, "_current_user"):
        uid = session.get("user_id")
        g._current_user = get_user(uid) if uid else None
    return g._current_user


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user():
            return redirect(url_for("login", next=_safe_next_arg(request.full_path)))
        return fn(*args, **kwargs)
    return wrapper


@app.context_processor
def inject_current_user():
    return {"current_user": current_user()}


def _safe_next_arg(target: str | None) -> str:
    """Normalise a candidate `next` URL down to a safe relative path.

    Prevents the classic open-redirect attack where ?next=https://evil.example
    sends a freshly-authenticated user to an attacker-controlled site.
    """
    if not target:
        return ""
    target = target.strip()
    if not target:
        return ""
    # Reject schemes, network-paths, and anything that resolves to a non-relative URL.
    if target.startswith(("//", "\\\\", "http://", "https://", "javascript:", "data:")):
        return ""
    parsed = urlparse(target)
    if parsed.scheme or parsed.netloc:
        return ""
    if not target.startswith("/"):
        return ""
    return target.rstrip("?")


def _owned_search_or_404(search_id: int) -> Search:
    s = get_search(search_id)
    user = current_user()
    if not s or not user or s.user_id != user.id:
        abort(404)
    return s


def _owned_candidate_or_404(candidate_id: int) -> tuple[Candidate, Search]:
    """Return (candidate, search) after verifying ownership in 2 queries."""
    c = get_candidate(candidate_id)
    user = current_user()
    if not c or not user:
        abort(404)
    s = get_search(c.search_id)
    if not s or s.user_id != user.id:
        abort(404)
    return c, s


def _normalize_category(value: str) -> str:
    value = (value or "").strip()
    return value[:120] if value else "General"


def _wants_json() -> bool:
    return (
        request.headers.get("Accept", "").startswith("application/json")
        or request.headers.get("X-Requested-With") == "XMLHttpRequest"
    )


# ------------- background jobs -------------

def _build_search_query(s: Search) -> str:
    """Single LinkedIn X-ray query with all of the user's filters intact."""
    return scraper.build_query(
        role=s.role,
        languages=s.languages,
        location=s.location,
        skills=s.skills,
        seniority=s.seniority,
        nationality=s.nationality,
    )


def _start_search_job(search_id: int, append: bool = False) -> bool:
    started = _start_job_atomic(
        search_id,
        mode="more" if append else "initial",
        message="Queued. Searching deeper..." if append else "Queued. Starting search...",
    )
    if not started:
        return False
    t = threading.Thread(
        target=run_search_job, args=(app, search_id, append), daemon=True,
        name=f"search-job-{search_id}",
    )
    t.start()
    return True


def _start_import_job(search_id: int, urls: list[str]) -> bool:
    started = _start_job_atomic(
        search_id,
        mode="import",
        message=f"Queued. Scraping {len(urls)} pasted LinkedIn profiles...",
    )
    if not started:
        return False
    t = threading.Thread(
        target=run_import_job, args=(app, search_id, urls), daemon=True,
        name=f"import-job-{search_id}",
    )
    t.start()
    return True


_AI_PARALLELISM = 8


def _analyze_one(cfg, s: Search, raw_p: scraper.RawProfile):
    return raw_p, ai_analyzer.analyze(
        provider=cfg["AI_PROVIDER"],
        google_api_key=cfg["GOOGLE_API_KEY"],
        gemini_model=cfg["GEMINI_MODEL"],
        anthropic_api_key=cfg["ANTHROPIC_API_KEY"],
        anthropic_model=cfg["ANTHROPIC_MODEL"],
        role=s.role,
        languages_wanted=s.languages or "",
        target_location=s.location or "",
        skills=s.skills or "",
        seniority_wanted=s.seniority or "",
        name=raw_p.name,
        headline=raw_p.headline,
        location=raw_p.location,
        snippet=raw_p.snippet,
    )


def _analyze_and_store_profiles(
    search_id: int,
    s: Search,
    profiles: list[scraper.RawProfile],
    target_batch: int,
    cfg,
    done_message: str,
) -> int:
    """Analyse profiles concurrently — AI calls are I/O bound, so threading wins."""
    _set_job(
        search_id,
        status="analyzing",
        total=len(profiles),
        progress=0,
        message=f"Analyzing {len(profiles)} profiles...",
    )

    added = 0
    completed = 0
    workers = max(1, min(_AI_PARALLELISM, len(profiles)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ai") as ex:
        futures = [ex.submit(_analyze_one, cfg, s, p) for p in profiles]
        for fut in as_completed(futures):
            completed += 1
            try:
                raw_p, analysis = fut.result()
            except Exception as e:
                log.exception("Analyzer thread crashed")
                _set_job(search_id, progress=completed, message=f"Skipped one profile: {e}")
                continue
            try:
                if find_candidate(s.id, raw_p.profile_url):
                    pass
                else:
                    create_candidate(
                        search_id=s.id,
                        batch=target_batch,
                        name=raw_p.name,
                        headline=raw_p.headline,
                        profile_url=raw_p.profile_url,
                        location=raw_p.location,
                        snippet=raw_p.snippet,
                        **analysis.to_storage(),
                    )
                    added += 1
            except DuplicateKeyError:
                pass
            except PyMongoError as e:
                log.exception("Mongo write failed for %s", raw_p.profile_url)
                _set_job(search_id, message=f"Database hiccup: {e}")
            _set_job(search_id, progress=completed)

    if added:
        try:
            update_search(search_id, active_batch=target_batch)
        except PyMongoError:
            log.exception("Failed to advance active_batch for search_id=%s", search_id)
    _set_job(
        search_id,
        status="done",
        active_batch=target_batch if added else int(getattr(s, "active_batch", 1) or 1),
        message=done_message.format(added=added),
    )
    return added


_MAX_PAGES_PER_CLICK = 3  # cap pages per "Find more" so a click can't run forever
_RESULTS_PER_PAGE = 10    # DDG/Google CSE both serve ~10 per page


def run_search_job(app_obj, search_id: int, append: bool = False):
    """Run search + AI analysis in a background thread.

    Strategy: ONE query (all the user's filters intact, no variations), and
    walk forward through pages. Each "Find more" click resumes from the next
    page, so we naturally surface new profiles instead of re-fetching the
    same first page repeatedly.
    """
    with app_obj.app_context():
        try:
            s = get_search(search_id)
            if not s:
                _set_job(search_id, status="error", message="Search no longer exists.")
                return

            cfg = app_obj.config
            existing_urls = candidate_urls(search_id)
            user_seen_urls = candidate_urls_for_user(s.user_id)
            batch_size = cfg["MAX_RESULTS_PER_SEARCH"]
            target_batch = int(getattr(s, "active_batch", 1) or 1) + 1 if append else 1
            ddg_region = scraper.ddg_region_for(s.location or "", s.nationality or "")
            query = _build_search_query(s)

            # Where to resume. Initial run starts at page 1; each "Find more"
            # click picks up where the last run left off.
            page = max(1, int(getattr(s, "page_cursor", 1) or 1)) if append else 1

            try:
                update_search(search_id, raw_query=query)
            except PyMongoError:
                log.warning("Could not persist raw_query for search_id=%s", search_id)

            raw: list[scraper.RawProfile] = []
            seen_new: set[str] = set()
            skipped_seen = 0
            skipped_user_seen = 0
            errors: list[str] = []
            pages_walked = 0
            last_page_yielded = page - 1

            while len(raw) < batch_size and pages_walked < _MAX_PAGES_PER_CLICK:
                _set_job(
                    search_id,
                    status="searching",
                    message=f"Querying public profiles… (page {page})",
                )
                try:
                    batch = scraper.search(
                        query,
                        provider=cfg["SEARCH_PROVIDER"],
                        serpapi_key=cfg["SERPAPI_KEY"],
                        google_api_key=cfg["GOOGLE_API_KEY"],
                        google_cse_id=cfg["GOOGLE_CSE_ID"],
                        timeout=cfg["REQUEST_TIMEOUT"],
                        max_results=batch_size * 2,
                        start_offset=(page - 1) * _RESULTS_PER_PAGE,
                        region=ddg_region,
                    )
                except scraper.SearchError as e:
                    errors.append(str(e))
                    break
                except Exception as e:
                    log.exception("Unexpected search error on page=%s", page)
                    errors.append(f"Unexpected search error: {e}")
                    break

                pages_walked += 1
                last_page_yielded = page
                if not batch:
                    # No more results from the backend.
                    break

                for raw_p in batch:
                    url = raw_p.profile_url
                    if not url or url in seen_new:
                        continue
                    if url in existing_urls:
                        skipped_seen += 1
                        continue
                    if url in user_seen_urls:
                        skipped_user_seen += 1
                        continue
                    seen_new.add(url)
                    raw.append(raw_p)
                    if len(raw) >= batch_size:
                        break
                page += 1

            # Persist the page cursor unconditionally so the next "Find more"
            # advances even if this run yielded only dupes.
            try:
                update_search(search_id, page_cursor=last_page_yielded + 1)
            except PyMongoError:
                log.warning("Could not persist page_cursor for search_id=%s", search_id)

            if not raw and errors:
                _set_job(search_id, status="error", message=errors[-1])
                return

            if not raw:
                skipped_total = skipped_seen + skipped_user_seen
                if skipped_total:
                    bits = []
                    if skipped_seen:
                        bits.append(f"{skipped_seen} already in this search")
                    if skipped_user_seen:
                        bits.append(f"{skipped_user_seen} you've seen in earlier searches")
                    detail = ", ".join(bits)
                    message = (
                        f"No new public profiles on this page. Skipped {detail}. "
                        "Click 'Find more candidates' to walk to the next page."
                    )
                else:
                    message = (
                        "No more results from the search engine for this query. "
                        "Try broadening the criteria."
                    )
                _set_job(search_id, status="done", progress=0, total=0, message=message)
                return

            _analyze_and_store_profiles(
                search_id,
                s,
                raw,
                target_batch,
                cfg,
                "Loaded {added} new candidates." if append else "Added {added} new candidates.",
            )
        except Exception as e:
            log.exception("run_search_job crashed for search_id=%s", search_id)
            _set_job(search_id, status="error", message=f"Search crashed: {e}")


def run_import_job(app_obj, search_id: int, urls: list[str]):
    """Scrape pasted public LinkedIn URLs + AI analysis in a background thread."""
    with app_obj.app_context():
        try:
            s = get_search(search_id)
            if not s:
                _set_job(search_id, status="error", message="Search no longer exists.")
                return

            cfg = app_obj.config
            target_batch = int(getattr(s, "active_batch", 1) or 1) + 1
            existing_urls = candidate_urls(search_id)
            urls = [url for url in urls if url and url not in existing_urls]
            if not urls:
                _set_job(
                    search_id,
                    status="done",
                    progress=0,
                    total=0,
                    message="No new pasted LinkedIn profile URLs. They are already loaded in this search.",
                )
                return

            _set_job(
                search_id,
                status="searching",
                message=f"Scraping {len(urls)} public LinkedIn profile URLs...",
            )
            profiles = scraper.scrape_public_linkedin_profiles(urls, timeout=cfg["REQUEST_TIMEOUT"])
            if not profiles:
                _set_job(
                    search_id,
                    status="done",
                    progress=0,
                    total=0,
                    message="No public LinkedIn profile URLs could be scraped.",
                )
                return
            _analyze_and_store_profiles(
                search_id,
                s,
                profiles,
                target_batch,
                cfg,
                "Imported {added} LinkedIn profile candidates.",
            )
        except Exception as e:
            log.exception("run_import_job crashed for search_id=%s", search_id)
            _set_job(search_id, status="error", message=f"Import crashed: {e}")


# ------------- routes -------------

@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user():
        return redirect(url_for("index"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not email or not password:
            flash("Email and password are required.", "error")
            return redirect(url_for("register"))
        if len(email) > 254 or "@" not in email:
            flash("Enter a valid email address.", "error")
            return redirect(url_for("register"))
        if len(password) < 8:
            flash("Use at least 8 characters for the password.", "error")
            return redirect(url_for("register"))
        if len(password) > 256:
            flash("Password is too long.", "error")
            return redirect(url_for("register"))
        if get_user_by_email(email):
            flash("An account with that email already exists.", "error")
            return redirect(url_for("login"))

        try:
            user = create_user(email=email, password_hash=generate_password_hash(password))
        except DuplicateKeyError:
            flash("An account with that email already exists.", "error")
            return redirect(url_for("login"))
        session["user_id"] = user.id
        session.permanent = True
        flash("Account created.", "success")
        return redirect(url_for("index"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user():
        return redirect(url_for("index"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = get_user_by_email(email) if email else None
        if not user or not check_password_hash(user.password_hash, password):
            flash("Invalid email or password.", "error")
            return redirect(url_for("login"))
        session["user_id"] = user.id
        session.permanent = True
        next_url = _safe_next_arg(request.args.get("next") or request.form.get("next"))
        return redirect(next_url or url_for("index"))
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    recent = list_recent_searches(current_user().id, limit=8)
    return render_template("index.html", recent=recent)


@app.route("/search", methods=["POST"])
@login_required
def search():
    role = request.form.get("role", "").strip()
    if not role:
        flash("A role is required.", "error")
        return redirect(url_for("index"))
    if len(role) > 200:
        flash("Role title is too long (max 200 chars).", "error")
        return redirect(url_for("index"))
    s = create_search(
        user_id=current_user().id,
        role=role,
        languages=request.form.get("languages", "Japanese").strip()[:200],
        location=request.form.get("location", "").strip()[:200],
        skills=request.form.get("skills", "").strip()[:300],
        seniority=request.form.get("seniority", "").strip()[:50],
        nationality=request.form.get("nationality", "").strip()[:100],
    )
    _start_search_job(s.id)
    return redirect(url_for("results", search_id=s.id))


@app.route("/results/<int:search_id>")
@login_required
def results(search_id: int):
    s = _owned_search_or_404(search_id)
    candidates = list_candidates(search_id, batch=s.active_batch)
    return render_template("results.html", search=s, candidates=candidates)


@app.route("/search/<int:search_id>/more", methods=["POST"])
@login_required
def more_candidates(search_id: int):
    _owned_search_or_404(search_id)
    if not _start_search_job(search_id, append=True):
        if _wants_json():
            return jsonify({"started": False, "message": "This search is still running."}), 409
        flash("This search is still running. Wait for it to finish before finding more.", "warning")
        return redirect(url_for("results", search_id=search_id))
    if _wants_json():
        return jsonify({"started": True})
    return redirect(url_for("results", search_id=search_id))


@app.route("/search/<int:search_id>/import-linkedin", methods=["POST"])
@login_required
def import_linkedin_profiles(search_id: int):
    _owned_search_or_404(search_id)
    urls = scraper.extract_linkedin_profile_urls(request.form.get("profile_urls", ""))
    if not urls:
        message = "Paste at least one LinkedIn /in/ profile URL."
        if _wants_json():
            return jsonify({"started": False, "message": message}), 400
        flash(message, "error")
        return redirect(url_for("results", search_id=search_id))

    if not _start_import_job(search_id, urls):
        if _wants_json():
            return jsonify({"started": False, "message": "This search is still running."}), 409
        flash("This search is still running. Wait for it to finish before importing profiles.", "warning")
        return redirect(url_for("results", search_id=search_id))
    if _wants_json():
        return jsonify({"started": True, "count": len(urls)})
    return redirect(url_for("results", search_id=search_id))


@app.route("/api/status/<int:search_id>")
@login_required
def api_status(search_id: int):
    s = _owned_search_or_404(search_id)
    job = _get_job(search_id)
    if job.get("status") == "unknown":
        job.update(status="done", progress=0, total=0, message="Search is not running.")
    active_batch = int(job.get("active_batch") or s.active_batch or 1)
    job["active_batch"] = active_batch
    job["candidates_so_far"] = count_candidates(search_id, batch=active_batch)
    # Strip internal-only timestamps from the wire payload.
    job.pop("finished_at", None)
    return jsonify(job)


@app.route("/api/candidates/<int:search_id>")
@login_required
def api_candidates(search_id: int):
    s = _owned_search_or_404(search_id)
    job = _get_job(search_id)
    active_batch = int(job.get("active_batch") or s.active_batch or 1)
    return jsonify([c.to_dict() for c in list_candidates(search_id, batch=active_batch)])


@app.route("/candidate/<int:cid>")
@login_required
def candidate(cid: int):
    c, _ = _owned_candidate_or_404(cid)
    return render_template("candidate.html", c=c)


@app.route("/candidate/<int:cid>/save", methods=["POST"])
@login_required
def save_candidate(cid: int):
    c, _ = _owned_candidate_or_404(cid)
    new_saved = not c.saved
    update = {"saved": new_saved}
    if new_saved and not c.category:
        update["category"] = "General"
    update_candidate(c.id, **update)
    if _wants_json():
        return jsonify({"saved": new_saved})
    return redirect(request.referrer or url_for("candidate", cid=cid))


@app.route("/candidate/<int:cid>/notes", methods=["POST"])
@login_required
def update_notes(cid: int):
    c, _ = _owned_candidate_or_404(cid)
    notes = (request.form.get("notes", "") or "")[:5000]
    update_candidate(c.id, notes=notes)
    return redirect(url_for("candidate", cid=cid))


@app.route("/candidate/<int:cid>/category", methods=["POST"])
@login_required
def update_category(cid: int):
    c, _ = _owned_candidate_or_404(cid)
    update_candidate(c.id, category=_normalize_category(request.form.get("category", "")))
    return redirect(request.referrer or url_for("saved"))


@app.route("/saved")
@login_required
def saved():
    cands = list_saved_candidates(current_user().id)
    categories = sorted({c.category or "General" for c in cands})
    selected_category = request.args.get("category", "").strip()
    if selected_category:
        cands = [c for c in cands if (c.category or "General") == selected_category]
    grouped: dict[str, list[Candidate]] = {}
    for c in cands:
        grouped.setdefault(c.category or "General", []).append(c)
    return render_template(
        "saved.html",
        candidates=cands,
        categories=categories,
        selected_category=selected_category,
        grouped=grouped,
    )


@app.route("/saved/download.xlsx")
@login_required
def download_saved():
    from openpyxl import Workbook
    from openpyxl.styles import Font

    cands = list_saved_candidates(current_user().id)
    wb = Workbook()
    ws = wb.active
    ws.title = "Saved candidates"
    headers = [
        "Category", "Name", "Headline", "Fit Score", "Languages", "Seniority",
        "Likely Employer", "Location", "Tags", "Contact Hints", "Notes",
        "LinkedIn URL", "Saved At",
    ]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for c in cands:
        ws.append([
            c.category or "General",
            c.name or "LinkedIn profile",
            c.headline or "",
            int(c.fit_score or 0),
            c.languages_detected or "",
            c.seniority_estimate or "",
            c.likely_employer or "",
            c.location or "",
            c.tags or "",
            c.contact_hints or "",
            c.notes or "",
            c.profile_url,
            c.created_at.strftime("%Y-%m-%d %H:%M") if c.created_at else "",
        ])
    for column in ws.columns:
        width = min(max((len(str(cell.value or "")) for cell in column), default=12) + 2, 55)
        ws.column_dimensions[column[0].column_letter].width = width
    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return send_file(
        buf,
        as_attachment=True,
        download_name="saved-candidates.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/searches")
@login_required
def searches():
    all_searches = list_user_searches(current_user().id)
    counts = candidate_counts_for_searches([s.id for s in all_searches])
    return render_template("searches.html", searches=all_searches, counts=counts)


@app.route("/search/<int:search_id>/delete", methods=["POST"])
@login_required
def delete_search(search_id: int):
    _owned_search_or_404(search_id)
    delete_search_record(search_id)
    with JOB_LOCK:
        JOBS.pop(search_id, None)
    flash("Search deleted.", "success")
    return redirect(url_for("searches"))


@app.route("/healthz")
def healthz():
    return {"ok": True}, 200


# ------------- error handlers -------------

@app.errorhandler(404)
def _err_404(e):
    if _wants_json():
        return jsonify({"error": "not found"}), 404
    return render_template("base.html"), 404


@app.errorhandler(413)
def _err_413(e):
    flash("That request was too large. Trim the input and try again.", "error")
    return redirect(request.referrer or url_for("index"))


@app.errorhandler(Exception)
def _err_generic(e):
    if isinstance(e, HTTPException):
        return e
    log.exception("Unhandled exception on %s", request.path)
    if _wants_json():
        return jsonify({"error": "internal server error"}), 500
    flash("Something went wrong. The team has been notified (in the logs).", "error")
    return redirect(url_for("index")), 302


# ------------- template filters -------------

@app.template_filter("fmtdate")
def fmtdate(v):
    if not v:
        return ""
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    return str(v)


@app.template_filter("score_color")
def score_color(score) -> str:
    try:
        s = int(score or 0)
    except (TypeError, ValueError):
        return "secondary"
    if s >= 80:
        return "success"
    if s >= 60:
        return "primary"
    if s >= 40:
        return "warning"
    return "secondary"


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
