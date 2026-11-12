"""HTML page routes for the Dual Light/Dark Campus Video Analytics Dashboard."""

from __future__ import annotations

from urllib.parse import urlsplit

from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    g,
    redirect,
    render_template,
    request,
    session as flask_session,
    url_for,
)

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES
from video_analytics.dashboard.auth import (
    authenticate_credentials,
    login_required,
    roles_required,
    verify_csrf,
)
from video_analytics.dataset.annotator import VALID_ANNOTATION_CONDITIONS
from video_analytics.storage.session import session_scope

views_bp = Blueprint("views", __name__)


def _safe_next_url(raw_next: str | None) -> str:
    """Prevent open redirects by allowing only local relative paths."""
    if not raw_next:
        return url_for("views.live_dashboard")
    parts = urlsplit(raw_next)
    if parts.scheme or parts.netloc or not raw_next.startswith("/") or raw_next.startswith("//"):
        return url_for("views.live_dashboard")
    return raw_next


@views_bp.route("/login", methods=["GET", "POST"])
def login() -> Response | str:
    """Render login page (Light/Dark theme aware) and authenticate Domain 0 users."""
    if getattr(g, "current_user", None) is not None:
        return redirect(url_for("views.live_dashboard"))

    error_msg: str | None = None
    next_target = request.args.get("next") or request.form.get("next")

    if request.method == "POST":
        if not verify_csrf():
            return render_template("login.html", error="Invalid CSRF token.", next_url=next_target), 403

        username = request.form.get("username", "")
        password = request.form.get("password", "")
        runtime = current_app.extensions["dashboard_runtime"]

        with session_scope(runtime.session_factory) as db_session:
            auth_user = authenticate_credentials(
                db_session,
                username=username,
                password_plaintext=password,
            )

        if auth_user is None:
            error_msg = "Invalid username or password."
        else:
            flask_session.clear()
            flask_session["user_id"] = auth_user.user_id
            return redirect(_safe_next_url(next_target))

    return render_template("login.html", error=error_msg, next_url=next_target)


@views_bp.post("/logout")
@login_required
def logout() -> Response:
    """Clear authenticated session and redirect to `/login`."""
    flask_session.clear()
    flash("Signed out cleanly.", "info")
    return redirect(url_for("views.login"))


@views_bp.get("/")
@login_required
def live_dashboard() -> str:
    """Primary Live Analytics view (MJPEG stream, KPI cards, 6-class counts, recent crossings)."""
    runtime = current_app.extensions["dashboard_runtime"]
    stats = runtime.build_stats_payload()
    clips = runtime.list_available_clips()
    selected_clip = (request.args.get("clip") or "").strip()
    return render_template(
        "live.html",
        active_nav="live",
        stats=stats,
        available_clips=clips,
        selected_clip=selected_clip,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/vault")
@roles_required("Admin")
def vault_view() -> str:
    """Admin-only Unified Project Data & Model Vault (`/vault`, `[REQ-CVA-22]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    cat = (request.args.get("category") or "raw_videos").strip()
    try:
        vault_init = runtime.list_vault_assets(cat, page=1, per_page=24)
    except Exception:
        vault_init = runtime.list_vault_assets("raw_videos", page=1, per_page=24)
    return render_template(
        "vault.html",
        active_nav="vault",
        vault_init=vault_init,
    )


@views_bp.get("/reports")
@login_required
def reports_view() -> str:
    """Historical Peak-Hour & Per-Class Chart.js Analytics + CSV Export view."""
    runtime = current_app.extensions["dashboard_runtime"]
    stats = runtime.build_stats_payload()
    return render_template(
        "reports.html",
        active_nav="reports",
        stats=stats,
    )


@views_bp.get("/annotate")
@roles_required("Admin")
def annotate_studio_view() -> str:
    """Admin-only COCO Pre-Annotation & CCTV Frame Extraction Studio (`/annotate`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    selected_clip = (request.args.get("clip") or "").strip()
    return render_template(
        "annotate.html",
        active_nav="annotate",
        available_clips=runtime.list_available_clips(),
        selected_clip=selected_clip,
        frames=runtime.annotator.list_frames(),
        routing_ctx=runtime.get_model_routing_context(),
        conditions=VALID_ANNOTATION_CONDITIONS,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/dataset")
@login_required
def dataset_studio_view() -> str:
    """Dataset Studio view: 8-Menu Thesis Workflow, Three Cautions, and 6-Point Health Check."""
    runtime = current_app.extensions["dashboard_runtime"]
    studio = runtime.load_dataset_studio_context()
    stats = runtime.build_stats_payload()
    return render_template(
        "dataset.html",
        active_nav="dataset",
        studio=studio,
        stats=stats,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/training")
@login_required
def training_view() -> str:
    """Dataset & Thesis E1-E4 Benchmark Leaderboard + Admin FP32 Training view."""
    runtime = current_app.extensions["dashboard_runtime"]
    bench = runtime.load_benchmark_context()
    stats = runtime.build_stats_payload()
    return render_template(
        "training.html",
        active_nav="training",
        bench=bench,
        training_state=stats["training"],
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/settings")
@login_required
def settings_view() -> str:
    """Camera, FP32 Detector Thresholds, and Virtual Counting Line Configuration view."""
    runtime = current_app.extensions["dashboard_runtime"]
    cfg_ctx = runtime.load_settings_context()
    return render_template(
        "settings.html",
        active_nav="settings",
        cfg=cfg_ctx,
    )

