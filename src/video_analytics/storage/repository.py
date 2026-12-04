"""Backward-compatible repository facade re-exporting `video_analytics.storage.repositories` (`[REQ-011-02]`)."""

from __future__ import annotations

from video_analytics.storage.repositories import (
    AnalyticsRepository,
    DEFAULT_CLASS_ORDER,
    DatasetRepository,
    ExperimentRepository,
    OperationsRepository,
    RbacRepository,
    _ensure_utc,
)

__all__ = [
    "AnalyticsRepository",
    "DEFAULT_CLASS_ORDER",
    "DatasetRepository",
    "ExperimentRepository",
    "OperationsRepository",
    "RbacRepository",
    "_ensure_utc",
]
