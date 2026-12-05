"""Compatibility route package shim delegating to `video_analytics.dashboard.blueprints`."""

from video_analytics.dashboard.blueprints import (
    ALL_DOMAIN_BLUEPRINTS,
    register_blueprints,
)
from video_analytics.dashboard.routes.api import api_bp
from video_analytics.dashboard.routes.views import _safe_next_url, views_bp

__all__ = [
    "ALL_DOMAIN_BLUEPRINTS",
    "_safe_next_url",
    "api_bp",
    "register_blueprints",
    "views_bp",
]
