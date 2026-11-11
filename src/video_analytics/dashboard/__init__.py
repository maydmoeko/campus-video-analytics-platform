"""Dual Light/Dark Mode Flask Web Dashboard package (`[REQ-CVA-10]`)."""

from video_analytics.dashboard.app import create_app
from video_analytics.dashboard.services import DashboardRuntime

__all__ = ["DashboardRuntime", "create_app"]

