"""HTML page routes for the Dual Light/Dark Campus Video Analytics Dashboard."""

from __future__ import annotations

from urllib.parse import urlsplit

from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    g,
    make_response,
    redirect,
    render_template,
    request,
    session as flask_session,
    url_for,
)

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES
from video_analytics.dashboard.auth import (
    authenticate_login_attempt,
    get_or_create_csrf_token,
    login_required,
    roles_required,
    verify_csrf,
)
from video_analytics.dataset.annotator import VALID_ANNOTATION_CONDITIONS
from video_analytics.storage.session import session_scope

views_bp = Blueprint("views", __name__)


def _safe_next_url(raw_next: str | None) -> str:
    """Prevent open redirects by allowing only strictly local single-slash relative paths."""
    if not raw_next:
        return url_for("views.live_dashboard")
    if any(ch in raw_next for ch in ("\\", "\r", "\n", "\t", "\x00")):
        return url_for("views.live_dashboard")
    if "%5c" in raw_next.lower():
        return url_for("views.live_dashboard")
    parts = urlsplit(raw_next)
    if (
        parts.scheme
        or parts.netloc
        or not raw_next.startswith("/")
        or raw_next.startswith("//")
        or not parts.path.startswith("/")
        or parts.path.startswith("//")
    ):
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
            auth_user, retry_after = authenticate_login_attempt(
                db_session,
                username=username,
                password_plaintext=password,
                client_ip=(request.remote_addr or "").strip() or None,
            )

        if retry_after is not None:
            resp = make_response(
                render_template(
                    "login.html",
                    error=f"Account temporarily locked due to repeated failed attempts. Retry in {retry_after}s.",
                    next_url=next_target,
                ),
                429,
            )
            resp.headers["Retry-After"] = str(retry_after)
            return resp
        if auth_user is None:
            error_msg = "Invalid username or password."
        else:
            flask_session.clear()
            flask_session["user_id"] = auth_user.user_id
            get_or_create_csrf_token()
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
    """Executive Campus Overview view (KPIs, live preview, 6-class proportions, recent crossings)."""
    runtime = current_app.extensions["dashboard_runtime"]
    stats = runtime.build_stats_payload(include_hourly=False)
    clips = runtime.list_available_clips()
    selected_clip = (request.args.get("clip") or "").strip()
    return render_template(
        "live.html",
        active_nav="live",
        view_mode="overview",
        stats=stats,
        available_clips=clips,
        selected_clip=selected_clip,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/monitor/live")
@views_bp.get("/live")
@login_required
def monitor_live_view() -> str:
    """Focused Live Gate theater view with telemetry HUD & stream controls (`Viewer`/`Operator`/`Admin`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    stats = runtime.build_stats_payload(include_hourly=False)
    clips = runtime.list_available_clips()
    selected_clip = (request.args.get("clip") or "").strip()
    return render_template(
        "live.html",
        active_nav="monitor_live",
        view_mode="live",
        stats=stats,
        available_clips=clips,
        selected_clip=selected_clip,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/monitor/events")
@views_bp.get("/events")
@login_required
def monitor_events_view() -> str:
    """Filtered, paginated crossing events audit stream (`Viewer`/`Operator`/`Admin`, `[REQ-008-03]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    events_init = runtime.query_events_page(page=1, per_page=25)
    return render_template(
        "monitor_events.html",
        active_nav="monitor_events",
        events_init=events_init,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/data/sessions")
@views_bp.get("/data/videos")
@roles_required("Admin")
def data_sessions_view() -> str:
    """Admin-only Recording Sessions & Clip Inventory (`/data/sessions`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    return render_template(
        "sessions.html",
        active_nav="sessions",
        sessions=runtime.list_video_sessions_and_clips(),
        available_clips=runtime.list_available_clips(),
        unregistered_clips=runtime.list_unregistered_raw_clips(),
        conditions=VALID_ANNOTATION_CONDITIONS,
        routing_ctx=runtime.get_model_routing_context(),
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
    """Historical Peak-Hour & Per-Class Chart.js Analytics + CSV Export view (`[REQ-008-04]`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    report = runtime.build_reports_summary(time_range="all")
    return render_template(
        "reports.html",
        active_nav="reports",
        stats=report,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/annotate")
@views_bp.get("/data/annotation")
@roles_required("Admin")
def annotate_studio_view() -> str:
    """Admin-only CVAT Task Manager, Pre-Label Bridge & Read-Only QA Frame Preview (`/annotate`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    selected_clip = (request.args.get("clip") or "").strip()
    return render_template(
        "annotate.html",
        active_nav="annotate",
        available_clips=runtime.list_available_clips(),
        selected_clip=selected_clip,
        frames=runtime.annotator.list_frames(),
        tasks=runtime.list_annotation_tasks(),
        sessions=runtime.list_video_sessions_and_clips(),
        datasets=runtime.list_datasets(),
        cvat_cfg=runtime.lifecycle_config.annotation_cvat,
        routing_ctx=runtime.get_model_routing_context(),
        conditions=VALID_ANNOTATION_CONDITIONS,
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/dataset")
@views_bp.get("/data/datasets")
@roles_required("Admin")
def dataset_studio_view() -> str:
    """Admin-only Dataset Studio: Versions, Leakage Checks, Freeze & Health Check (`/dataset`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    studio = runtime.load_dataset_studio_context()
    return render_template(
        "dataset.html",
        active_nav="dataset",
        studio=studio,
        datasets=runtime.list_datasets(),
        sessions=runtime.list_video_sessions_and_clips(),
        campus_classes=EXPECTED_CAMPUS_CLASSES,
    )


@views_bp.get("/training")
@views_bp.get("/models/training")
@roles_required("Admin")
def training_view() -> str:
    """Admin-only focused Training Studio view (`/training`, `/models/training`)."""
    runtime = current_app.extensions["dashboard_runtime"]
    datasets = runtime.list_datasets()
    frozen_datasets = [d for d in datasets if d.get("status") == "frozen"]
    return render_template(
        "training.html",
        active_nav="training",
        datasets=datasets,
        frozen_datasets=frozen_datasets,
        jobs=runtime.list_training_jobs(),
        training_state=runtime.get_training_state(),
        training_base_scale=runtime.lifecycle_config.model_routing.training_base_scale,
    )


@views_bp.get("/models/evaluation")
@roles_required("Admin")
def models_evaluation_view() -> str:
    """Admin-only Quantitative Evaluation & 4-Gate Certification view."""
    runtime = current_app.extensions["dashboard_runtime"]
    return render_template(
        "models_evaluation.html",
        active_nav="evaluation",
        eval_ctx=runtime.load_evaluation_context(),
        experiments=runtime.list_experiments_summary(),
    )


@views_bp.get("/models/registry")
@roles_required("Admin")
def models_registry_view() -> str:
    """Admin-only Model Registry & 4-Slot YOLOv8 Live Promotion view."""
    runtime = current_app.extensions["dashboard_runtime"]
    return render_template(
        "models_registry.html",
        active_nav="registry",
        models=runtime.list_model_versions(),
        routing_ctx=runtime.get_model_routing_context(),
    )


@views_bp.get("/pipeline/runs")
@roles_required("Admin", "Operator")
def pipeline_runs_view() -> str:
    """Operator/Admin Pipeline Runs & Stream Control view."""
    runtime = current_app.extensions["dashboard_runtime"]
    return render_template(
        "pipeline.html",
        active_nav="pipeline_runs",
        subtab="runs",
        runs=runtime.list_pipeline_runs(),
        available_clips=runtime.list_available_clips(),
        cfg=runtime.load_settings_context(),
    )


@views_bp.get("/pipeline/lines")
@roles_required("Admin", "Operator")
def pipeline_lines_view() -> str:
    """Operator/Admin Virtual Counting Lines Calibration view."""
    runtime = current_app.extensions["dashboard_runtime"]
    return render_template(
        "pipeline.html",
        active_nav="pipeline_lines",
        subtab="lines",
        runs=[],
        available_clips=runtime.list_available_clips(),
        cfg=runtime.load_settings_context(),
    )


@views_bp.get("/pipeline/sources")
@roles_required("Admin", "Operator")
def pipeline_sources_view() -> str:
    """Operator/Admin Camera & Stream Sources view."""
    runtime = current_app.extensions["dashboard_runtime"]
    return render_template(
        "pipeline.html",
        active_nav="pipeline_sources",
        subtab="sources",
        runs=[],
        available_clips=runtime.list_available_clips(),
        cfg=runtime.load_settings_context(),
    )


@views_bp.get("/experiments")
@roles_required("Admin", "Operator")
def experiments_view() -> str:
    """E1-E4 Thesis Experiment Comparison Table + CSV / LaTeX Export (read-only for Operator)."""
    runtime = current_app.extensions["dashboard_runtime"]
    exp_filter = (request.args.get("experiment") or "").strip() or None
    rows = runtime.list_experiments_summary(experiment_code=exp_filter)
    return render_template(
        "experiments.html",
        active_nav="experiments",
        experiments=rows,
        exp_filter=exp_filter or "",
    )


@views_bp.get("/admin/users")
@roles_required("Admin")
def admin_users_view() -> str:
    """Admin-only Users, Roles & HTTP 429 Account Lockout Management."""
    runtime = current_app.extensions["dashboard_runtime"]
    data = runtime.list_users_and_roles()
    return render_template(
        "admin_users.html",
        active_nav="admin_users",
        roles=data["roles"],
        users=data["users"],
    )


@views_bp.get("/settings")
@views_bp.get("/admin/settings")
@roles_required("Admin")
def settings_view() -> str:
    """Admin-only Camera, FP32 Detector Thresholds, and 4-Slot Routing Settings view."""
    runtime = current_app.extensions["dashboard_runtime"]
    cfg_ctx = runtime.load_settings_context()
    return render_template(
        "settings.html",
        active_nav="settings",
        cfg=cfg_ctx,
    )


@views_bp.get("/admin/health")
@roles_required("Admin")
def admin_health_view() -> str:
    """Admin-only GTX 1080 FP32, DB Dialect, CVAT & Disk Health view."""
    runtime = current_app.extensions["dashboard_runtime"]
    return render_template(
        "admin_health.html",
        active_nav="admin_health",
        health=runtime.get_system_health(),
    )

