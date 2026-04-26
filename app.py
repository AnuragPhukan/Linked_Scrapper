import threading
from datetime import datetime
from functools import wraps
from io import BytesIO

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, session, url_for
from pymongo.errors import DuplicateKeyError
from werkzeug.security import check_password_hash, generate_password_hash

import ai_analyzer
import scraper
from config import Config
from models import (
    Candidate,
    Search,
    User,
    candidate_urls,
    count_candidates,
    count_users,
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


app = Flask(__name__)
app.config.from_object(Config)
init_storage(app.config["MONGODB_URI"], app.config["MONGODB_DB"])


# In-memory job tracker. Fine for a single-worker Render instance.
JOBS: dict[int, dict] = {}
JOB_LOCK = threading.Lock()


def current_user() -> User | None:
    uid = session.get("user_id")
    if not uid:
        return None
    return get_user(uid)


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user():
            return redirect(url_for("login", next=request.full_path.rstrip("?")))
        return fn(*args, **kwargs)
    return wrapper


@app.context_processor
def inject_current_user():
    return {"current_user": current_user()}


def _owned_search_or_404(search_id: int) -> Search:
    s = get_search(search_id)
    user = current_user()
    if not s or not user or s.user_id != user.id:
        abort(404)
    return s


def _owned_candidate_or_404(candidate_id: int) -> Candidate:
    c = get_candidate(candidate_id)
    user = current_user()
    if not c or not user or not c.search or c.search.user_id != user.id:
        abort(404)
    return c


def _normalize_category(value: str) -> str:
    value = (value or "").strip()
    return value[:120] if value else "General"


def _set_job(search_id: int, **kwargs):
    with JOB_LOCK:
        JOBS.setdefault(search_id, {"status": "queued", "progress": 0, "total": 0, "message": ""})
        JOBS[search_id].update(kwargs)


def _get_job(search_id: int) -> dict:
    with JOB_LOCK:
        return dict(JOBS.get(search_id, {"status": "unknown", "progress": 0, "total": 0}))


def _is_active_job(search_id: int) -> bool:
    return _get_job(search_id).get("status") in {"queued", "searching", "analyzing"}


def _search_query_for(s: Search) -> str:
    return scraper.build_query(
        role=s.role,
        languages=s.languages,
        location=s.location,
        skills=s.skills,
        seniority=s.seniority,
        nationality=s.nationality,
    )


def _start_search_job(search_id: int, append: bool = False):
    _set_job(
        search_id,
        status="queued",
        progress=0,
        total=0,
        mode="more" if append else "initial",
        message="Queued. Searching deeper..." if append else "Queued. Starting search...",
    )
    t = threading.Thread(target=run_search_job, args=(app, search_id, append), daemon=True)
    t.start()


def run_search_job(app_obj, search_id: int, append: bool = False):
    """Run scraping + AI analysis in a background thread."""
    with app_obj.app_context():
        s = get_search(search_id)
        if not s:
            return

        cfg = app_obj.config
        existing_urls = candidate_urls(search_id)
        batch_size = cfg["MAX_RESULTS_PER_SEARCH"]
        fetch_limit = batch_size if not append else min(len(existing_urls) + batch_size, 100)
        _set_job(
            search_id,
            status="searching",
            message=(
                f"Looking beyond {len(existing_urls)} saved results..."
                if append else "Querying public profiles..."
            ),
        )
        query = _search_query_for(s)
        update_search(search_id, raw_query=query)

        try:
            raw = scraper.search(
                query,
                provider=cfg["SEARCH_PROVIDER"],
                serpapi_key=cfg["SERPAPI_KEY"],
                google_api_key=cfg["GOOGLE_API_KEY"],
                google_cse_id=cfg["GOOGLE_CSE_ID"],
                timeout=cfg["REQUEST_TIMEOUT"],
                max_results=fetch_limit,
            )
        except scraper.SearchError as e:
            _set_job(search_id, status="error", message=str(e))
            return
        except Exception as e:
            _set_job(search_id, status="error", message=f"Unexpected search error: {e}")
            return

        seen_new = set()
        to_analyze = []
        for raw_p in raw:
            if raw_p.profile_url in existing_urls or raw_p.profile_url in seen_new:
                continue
            seen_new.add(raw_p.profile_url)
            to_analyze.append(raw_p)
            if len(to_analyze) >= batch_size:
                break

        if not to_analyze:
            _set_job(
                search_id,
                status="done",
                progress=0,
                total=0,
                message=(
                    "No additional public profiles found. Try broadening the search criteria."
                    if append else
                    "No public profiles matched. Try broader keywords or fewer constraints."
                ),
            )
            return

        _set_job(
            search_id,
            status="analyzing",
            total=len(to_analyze),
            progress=0,
            message=f"Analyzing {len(to_analyze)} new profiles...",
        )

        added = 0
        for i, raw_p in enumerate(to_analyze, 1):
            try:
                analysis = ai_analyzer.analyze(
                    provider=cfg["AI_PROVIDER"],
                    google_api_key=cfg["GOOGLE_API_KEY"],
                    gemini_model=cfg["GEMINI_MODEL"],
                    anthropic_api_key=cfg["ANTHROPIC_API_KEY"],
                    anthropic_model=cfg["ANTHROPIC_MODEL"],
                    role=s.role,
                    languages_wanted=s.languages or "",
                    skills=s.skills or "",
                    seniority_wanted=s.seniority or "",
                    name=raw_p.name,
                    headline=raw_p.headline,
                    location=raw_p.location,
                    snippet=raw_p.snippet,
                )
                if find_candidate(s.id, raw_p.profile_url):
                    continue
                create_candidate(
                    search_id=s.id,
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
            except Exception as e:
                _set_job(search_id, message=f"Skipped one profile: {e}")
            _set_job(search_id, progress=i)

        _set_job(search_id, status="done", message=f"Added {added} new candidates.")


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
        if len(password) < 8:
            flash("Use at least 8 characters for the password.", "error")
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
        user = get_user_by_email(email)
        if not user or not check_password_hash(user.password_hash, password):
            flash("Invalid email or password.", "error")
            return redirect(url_for("login"))
        session["user_id"] = user.id
        return redirect(request.args.get("next") or url_for("index"))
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
    s = create_search(
        user_id=current_user().id,
        role=role,
        languages=request.form.get("languages", "Japanese").strip(),
        location=request.form.get("location", "").strip(),
        skills=request.form.get("skills", "").strip(),
        seniority=request.form.get("seniority", "").strip(),
        nationality=request.form.get("nationality", "").strip(),
    )
    _start_search_job(s.id)
    return redirect(url_for("results", search_id=s.id))


@app.route("/results/<int:search_id>")
@login_required
def results(search_id: int):
    s = _owned_search_or_404(search_id)
    candidates = list_candidates(search_id)
    return render_template("results.html", search=s, candidates=candidates)


@app.route("/search/<int:search_id>/more", methods=["POST"])
@login_required
def more_candidates(search_id: int):
    _owned_search_or_404(search_id)
    if _is_active_job(search_id):
        flash("This search is still running. Wait for it to finish before finding more.", "warning")
        return redirect(url_for("results", search_id=search_id))
    _start_search_job(search_id, append=True)
    return redirect(url_for("results", search_id=search_id))


@app.route("/api/status/<int:search_id>")
@login_required
def api_status(search_id: int):
    _owned_search_or_404(search_id)
    job = _get_job(search_id)
    if job.get("status") == "unknown":
        job.update(status="done", progress=0, total=0, message="Search is not running.")
    job["candidates_so_far"] = count_candidates(search_id)
    return jsonify(job)


@app.route("/api/candidates/<int:search_id>")
@login_required
def api_candidates(search_id: int):
    _owned_search_or_404(search_id)
    return jsonify([c.to_dict() for c in list_candidates(search_id)])


@app.route("/candidate/<int:cid>")
@login_required
def candidate(cid: int):
    c = _owned_candidate_or_404(cid)
    return render_template("candidate.html", c=c)


@app.route("/candidate/<int:cid>/save", methods=["POST"])
@login_required
def save_candidate(cid: int):
    c = _owned_candidate_or_404(cid)
    new_saved = not c.saved
    update = {"saved": new_saved}
    if new_saved and not c.category:
        update["category"] = "General"
    update_candidate(c.id, **update)
    if request.headers.get("Accept") == "application/json":
        return jsonify({"saved": new_saved})
    return redirect(request.referrer or url_for("candidate", cid=cid))


@app.route("/candidate/<int:cid>/notes", methods=["POST"])
@login_required
def update_notes(cid: int):
    c = _owned_candidate_or_404(cid)
    update_candidate(c.id, notes=request.form.get("notes", ""))
    return redirect(url_for("candidate", cid=cid))


@app.route("/candidate/<int:cid>/category", methods=["POST"])
@login_required
def update_category(cid: int):
    c = _owned_candidate_or_404(cid)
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
    grouped = {}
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
            c.fit_score or 0,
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
        width = min(max(len(str(cell.value or "")) for cell in column) + 2, 55)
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
    return render_template("searches.html", searches=all_searches)


@app.route("/search/<int:search_id>/delete", methods=["POST"])
@login_required
def delete_search(search_id: int):
    _owned_search_or_404(search_id)
    delete_search_record(search_id)
    flash("Search deleted.", "success")
    return redirect(url_for("searches"))


@app.template_filter("fmtdate")
def fmtdate(v):
    if not v:
        return ""
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    return str(v)


@app.template_filter("score_color")
def score_color(score: int) -> str:
    try:
        s = int(score or 0)
    except Exception:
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
    app.run(host="0.0.0.0", port=port, debug=True)
