"""Domain Blueprint registry & legacy `views.*` / `api.*` endpoint compatibility (`[REQ-010-02]`)."""

from __future__ import annotations

from typing import Any

from flask import Flask, url_for

from video_analytics.dashboard.blueprints.admin import admin_bp
from video_analytics.dashboard.blueprints.auth import auth_bp
from video_analytics.dashboard.blueprints.data_studio import data_studio_bp
from video_analytics.dashboard.blueprints.experiments import experiments_bp
from video_analytics.dashboard.blueprints.models_ml import models_ml_bp
from video_analytics.dashboard.blueprints.monitor import monitor_bp
from video_analytics.dashboard.blueprints.pipeline import pipeline_bp

ALL_DOMAIN_BLUEPRINTS = (
    auth_bp,
    monitor_bp,
    data_studio_bp,
    models_ml_bp,
    pipeline_bp,
    experiments_bp,
    admin_bp,
)


def register_blueprints(app: Flask) -> None:
    """Register all 7 vertical domain blueprints and install O(1) legacy endpoint resolution."""
    for bp in ALL_DOMAIN_BLUEPRINTS:
        app.register_blueprint(bp)

    # Build O(1) lookup from short function name -> domain blueprint endpoint (`<domain>.<fn>`)
    legacy_endpoint_map: dict[str, str] = {}
    for endpoint_name in app.view_functions:
        if "." not in endpoint_name:
            continue
        _bp_name, short_fn = endpoint_name.split(".", 1)
        legacy_endpoint_map[f"views.{short_fn}"] = endpoint_name
        legacy_endpoint_map[f"api.{short_fn}"] = endpoint_name

    def _resolve_legacy_endpoint(
        error: Exception, endpoint: str, values: dict[str, Any]
    ) -> str:
        mapped = legacy_endpoint_map.get(endpoint)
        if mapped is not None:
            return url_for(mapped, **values)
        raise error

    app.url_build_error_handlers.append(_resolve_legacy_endpoint)


__all__ = [
    "ALL_DOMAIN_BLUEPRINTS",
    "admin_bp",
    "auth_bp",
    "data_studio_bp",
    "experiments_bp",
    "models_ml_bp",
    "monitor_bp",
    "pipeline_bp",
    "register_blueprints",
]
