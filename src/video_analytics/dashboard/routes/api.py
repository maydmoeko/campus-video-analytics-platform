"""Compatibility re-export shim; domain REST/MJPEG routes now reside in `dashboard/blueprints/`."""

from video_analytics.dashboard.blueprints.monitor import monitor_bp as api_bp

__all__ = ["api_bp"]
