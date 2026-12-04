"""Dual Light/Dark Mode Flask 3.x Web Dashboard package (`[REQ-CVA-10]`, `SPEC-010`)."""

from video_analytics.dashboard.app import create_app
from video_analytics.dashboard.services import DashboardRuntime, ServiceContainer

__all__ = ["DashboardRuntime", "ServiceContainer", "create_app"]
