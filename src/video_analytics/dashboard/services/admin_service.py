"""Admin user management, lockout reset, and workstation health service mixin."""

from __future__ import annotations

import shutil
from typing import Any

from sqlalchemy import select

from video_analytics.common.hardware import detect_host_hardware
from video_analytics.storage.models import Role, User
from video_analytics.storage.session import session_scope


class AdminOpsServiceMixin:
    """RBAC user lifecycle and host runtime health reporting (`Admin` only)."""

    def list_users_and_roles(self) -> dict[str, Any]:
        """List non-deleted users with roles, lockout status, and last login timestamps."""
        with session_scope(self.session_factory) as session:
            roles = session.scalars(select(Role).order_by(Role.role_id.asc())).all()
            role_map = {int(r.role_id): r.role_name for r in roles}
            users = session.scalars(
                select(User).where(User.not_deleted()).order_by(User.user_id.asc())
            ).all()
            return {
                "roles": [r.role_name for r in roles],
                "users": [
                    {
                        "user_id": int(u.user_id),
                        "username": u.username,
                        "email": u.email,
                        "role_name": role_map.get(int(u.role_id), "Viewer"),
                        "is_active": bool(u.is_active),
                        "failed_login_attempts": int(u.failed_login_attempts or 0),
                        "locked_until": u.locked_until.isoformat() if u.locked_until else None,
                        "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None,
                    }
                    for u in users
                ],
            }

    def create_rbac_user(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create or update an RBAC user via Admin Tools."""
        from video_analytics.dashboard.auth import ensure_user

        username = str(payload.get("username") or "").strip()
        email = str(payload.get("email") or "").strip()
        password = str(payload.get("password") or "")
        role_name = str(payload.get("role_name") or "Viewer").strip()
        with session_scope(self.session_factory) as session:
            user = ensure_user(
                session,
                username=username,
                email=email,
                password_plaintext=password,
                role_name=role_name,
            )
            return {
                "user_id": int(user.user_id),
                "username": user.username,
                "email": user.email,
                "role_name": role_name,
            }

    def unlock_user_account(self, user_id: int) -> dict[str, Any]:
        """Reset failed login counter & lockout timestamp for `user_id`."""
        with session_scope(self.session_factory) as session:
            user = session.get(User, int(user_id))
            if user is None or user.deleted_at is not None:
                raise ValueError(f"user_id={user_id} not found")
            user.failed_login_attempts = 0
            user.locked_until = None
            return {"user_id": int(user.user_id), "username": user.username, "unlocked": True}

    def get_host_hardware_summary(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """Return detected host GPU/CPU/RAM/precision profile for dashboard UI and API."""
        return detect_host_hardware(force_refresh=force_refresh).to_dict()

    def get_system_health(self) -> dict[str, Any]:
        """Return detected host GPU/CPU/precision, DB dialect, CVAT config, disk usage, and active worker health."""
        total_b, _used_b, free_b = shutil.disk_usage(self.repo_root)
        active_job = next(
            (j for j in self.list_training_jobs(limit=5) if j["status"] == "running"),
            None,
        )
        hw = self.get_host_hardware_summary()
        return {
            "gpu_target": hw["gpu_name"],
            "precision_mode": hw["precision_summary"],
            "hardware": hw,
            "db_dialect": self.engine.dialect.name,
            "cvat": {
                "enabled": bool(self.lifecycle_config.annotation_cvat.cvat_url),
                "base_url": self.lifecycle_config.annotation_cvat.cvat_url,
                "use_sahi": bool(self.lifecycle_config.annotation_cvat.sahi_tile_size > 0),
                "test_skip_prelabel": bool(self.lifecycle_config.annotation_cvat.test_skip_prelabel),
            },
            "disk_free_gb": round(free_b / (1024**3), 2),
            "disk_total_gb": round(total_b / (1024**3), 2),
            "stream_running": self.orchestrator.get_snapshot().status == "running",
            "active_training_job": active_job,
        }
