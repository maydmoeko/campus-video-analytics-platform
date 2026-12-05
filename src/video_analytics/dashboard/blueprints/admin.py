"""Group 6 Admin Blueprint: RBAC Users, Lockout Reset, Threshold Settings & System Health."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template

from video_analytics.common.config import ConfigValidationError
from video_analytics.dashboard.auth import login_required, roles_required
from video_analytics.dashboard.errors import ResourceNotFoundError, sanitize_error_message
from video_analytics.dashboard.extensions import get_container
from video_analytics.dashboard.schemas import read_json_object

admin_bp = Blueprint("admin", __name__)


@admin_bp.get("/admin/users")
@roles_required("Admin")
def admin_users_view() -> str:
    """Admin-only Users, Roles & HTTP 429 Account Lockout Management."""
    container = get_container()
    data = container.admin.list_users_and_roles()
    return render_template(
        "admin/admin_users.html",
        active_nav="admin_users",
        roles=data["roles"],
        users=data["users"],
    )


@admin_bp.get("/settings")
@admin_bp.get("/admin/settings")
@roles_required("Admin")
def settings_view() -> str:
    """Admin-only Camera, Detector Thresholds, and 4-Slot Routing Settings view."""
    container = get_container()
    cfg_ctx = container.routing.load_settings_context()
    return render_template(
        "admin/settings.html",
        active_nav="settings",
        cfg=cfg_ctx,
    )


@admin_bp.get("/admin/health")
@roles_required("Admin")
def admin_health_view() -> str:
    """Admin-only GPU/CPU Precision, DB Dialect, CVAT & Disk Health view."""
    container = get_container()
    return render_template(
        "admin/admin_health.html",
        active_nav="admin_health",
        health=container.admin.get_system_health(),
    )


@admin_bp.post("/api/settings")
@roles_required("Admin")
def api_update_settings() -> tuple[Response, int]:
    """Update FP32 detector thresholds and virtual counting line configuration."""
    container = get_container()
    payload = read_json_object()
    try:
        updated = container.pipeline.update_settings(payload)
    except (ConfigValidationError, ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(updated), 200


@admin_bp.get("/api/admin/users")
@roles_required("Admin")
def api_admin_list_users() -> Response:
    """List RBAC users, lockouts, and login telemetry (`Admin` only)."""
    container = get_container()
    return jsonify(container.admin.list_users_and_roles())


@admin_bp.post("/api/admin/users")
@roles_required("Admin")
def api_admin_create_user() -> tuple[Response, int]:
    """Create or update an RBAC user account (`Admin` only)."""
    container = get_container()
    payload = read_json_object()
    try:
        res = container.admin.create_rbac_user(payload)
    except (ValueError, TypeError) as exc:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400
    return jsonify(res), 201


@admin_bp.post("/api/admin/users/<int:user_id>/unlock")
@roles_required("Admin")
def api_admin_unlock_user(user_id: int) -> tuple[Response, int]:
    """Clear HTTP 429 lockout on `user_id` (`Admin` only)."""
    container = get_container()
    try:
        res = container.admin.unlock_user_account(user_id)
    except ValueError as exc:
        raise ResourceNotFoundError(str(exc)) from exc
    return jsonify(res), 200


@admin_bp.get("/api/admin/health")
@roles_required("Admin")
def api_admin_health() -> Response:
    """Return GPU, DB, CVAT, and disk health telemetry (`Admin` only)."""
    container = get_container()
    return jsonify(container.admin.get_system_health())


@admin_bp.get("/api/system/hardware")
@login_required
def api_system_hardware() -> Response:
    """Return dynamically detected host GPU, CPU, RAM, and recommended ML precision profile."""
    container = get_container()
    return jsonify(container.admin.get_host_hardware_summary())
