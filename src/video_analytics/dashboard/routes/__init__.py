"""Flask blueprints for the Campus Video Analytics Dashboard."""

from video_analytics.dashboard.routes.api import api_bp
from video_analytics.dashboard.routes.views import views_bp

__all__ = ["api_bp", "views_bp"]

