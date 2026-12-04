"""Compatibility re-export shim; domain HTML views now reside in `dashboard/blueprints/`."""

from video_analytics.dashboard.blueprints.auth import _safe_next_url
from video_analytics.dashboard.blueprints.monitor import monitor_bp as views_bp

__all__ = ["_safe_next_url", "views_bp"]
