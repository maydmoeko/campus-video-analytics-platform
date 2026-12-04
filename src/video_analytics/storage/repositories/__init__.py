"""Domain-split repositories composed into unified `AnalyticsRepository` (`[REQ-011-02]`)."""

from __future__ import annotations

from video_analytics.storage.repositories.base import (
    BaseRepository,
    DEFAULT_CLASS_ORDER,
    _ensure_utc,
)
from video_analytics.storage.repositories.dataset_repo import DatasetRepository
from video_analytics.storage.repositories.experiment_repo import ExperimentRepository
from video_analytics.storage.repositories.operations_repo import OperationsRepository
from video_analytics.storage.repositories.rbac_repo import RbacRepository


class AnalyticsRepository(
    RbacRepository,
    OperationsRepository,
    DatasetRepository,
    ExperimentRepository,
):
    """Unified 4-domain persistence facade preserving full `AnalyticsRepository` API parity."""


__all__ = [
    "AnalyticsRepository",
    "BaseRepository",
    "DEFAULT_CLASS_ORDER",
    "DatasetRepository",
    "ExperimentRepository",
    "OperationsRepository",
    "RbacRepository",
    "_ensure_utc",
]
