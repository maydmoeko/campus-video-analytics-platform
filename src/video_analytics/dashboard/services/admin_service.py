"""Admin user management, lockout reset, and workstation health service."""

from __future__ import annotations

import shutil
from typing import Any

from video_analytics.common.hardware import detect_host_hardware
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.dashboard.services.training_service import TrainingService
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.session import check_database_health


class AdminOpsService:
    """Typed RBAC user lifecycle and host runtime health service (`Admin` only)."""

    def __init__(self, ctx: ServiceContext, training: TrainingService) -> None:
        self.ctx = ctx
        self.training = training

    def list_users_and_roles(self) -> dict[str, Any]:
        """List non-deleted users joined with roles in a single DB scope."""
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            roles = repo.list_roles()
            role_map = {int(r.role_id): r.role_name for r in roles}
            users = repo.list_active_users()
        return {
            "roles": [r.role_name for r in roles],
            "users": [
                {
                    "user_id": int(u.user_id),
                    "username": u.username,
                    "email": u.email,
                    "role_name": role_map.get(int(u.role_id), "Admin"),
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
        requested_role = str(payload.get("role_name") or "Admin").strip()
        if requested_role != "Admin":
            raise ValueError("Admin is the only supported user role.")
        role_name = "Admin"
        with self.ctx.db_scope() as session:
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
        with self.ctx.db_scope() as session:
            user = AnalyticsRepository(session).reset_user_lockout(int(user_id))
            return {
                "user_id": int(user.user_id),
                "username": user.username,
                "unlocked": True,
            }

    def get_host_hardware_summary(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """Return detected host GPU/CPU/RAM/precision profile for dashboard UI and API."""
        return detect_host_hardware(force_refresh=force_refresh).to_dict()

    def check_readiness(self) -> tuple[bool, dict[str, str]]:
        """Lightweight `/healthz` readiness probe without leaking host filesystem paths."""
        db_ok = check_database_health(self.ctx.engine)
        return db_ok, {
            "status": "ok" if db_ok else "degraded",
            "db": "ok" if db_ok else "unavailable",
        }

    def get_system_health(self) -> dict[str, Any]:
        """Return detected host GPU/CPU/precision, DB dialect, CVAT config, disk usage, and worker health."""
        total_b, _used_b, free_b = shutil.disk_usage(self.ctx.repo_root)
        active_job = next(
            (j for j in self.training.list_training_jobs(limit=5) if j["status"] == "running"),
            None,
        )
        hw = self.get_host_hardware_summary()
        lc_cvat = self.ctx.lifecycle_config.annotation_cvat
        return {
            "gpu_target": hw["gpu_name"],
            "precision_mode": hw["precision_summary"],
            "hardware": hw,
            "db_dialect": self.ctx.engine.dialect.name,
            "cvat": {
                "enabled": bool(lc_cvat.cvat_url),
                "base_url": lc_cvat.cvat_url,
                "use_sahi": bool(lc_cvat.sahi_tile_size > 0),
                "test_skip_prelabel": bool(lc_cvat.test_skip_prelabel),
            },
            "disk_free_gb": round(free_b / (1024**3), 2),
            "disk_total_gb": round(total_b / (1024**3), 2),
            "stream_running": self.ctx.orchestrator.get_snapshot().status == "running",
            "active_training_job": active_job,
        }


AdminOpsServiceMixin = AdminOpsService
