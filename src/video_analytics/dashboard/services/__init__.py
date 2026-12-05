"""Composed service package powering the Campus Video Analytics Flask dashboard."""

from __future__ import annotations

import subprocess

from video_analytics.dashboard.services.admin_service import (
    AdminOpsService,
    AdminOpsServiceMixin,
)
from video_analytics.dashboard.services.container import ServiceContainer
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.dashboard.services.cvat_service import (
    CvatAnnotationService,
    CvatAnnotationServiceMixin,
)
from video_analytics.dashboard.services.dataset_service import (
    DatasetStudioService,
    DatasetVaultServiceMixin,
)
from video_analytics.dashboard.services.evaluation_service import (
    EvaluationService,
    EvaluationServiceMixin,
)
from video_analytics.dashboard.services.monitor_service import (
    MonitorAnalyticsService,
    MonitorAnalyticsServiceMixin,
)
from video_analytics.dashboard.services.pipeline_service import (
    PipelineControlService,
    PipelineServiceMixin,
)
from video_analytics.dashboard.services.routing_service import (
    ModelRoutingService,
    ModelRoutingServiceMixin,
)
from video_analytics.dashboard.services.runtime import DashboardRuntime
from video_analytics.dashboard.services.session_service import (
    VideoSessionService,
    VideoSessionServiceMixin,
)
from video_analytics.dashboard.services.training_observability import (
    TrainingObservabilityMixin,
    TrainingObservabilityService,
)
from video_analytics.dashboard.services.training_service import (
    _SCALE_TO_SHORT,
    _SCALE_TO_YOLO,
    TrainingService,
    TrainingServiceMixin,
)

__all__ = [
    "AdminOpsService",
    "AdminOpsServiceMixin",
    "CvatAnnotationService",
    "CvatAnnotationServiceMixin",
    "DashboardRuntime",
    "DatasetStudioService",
    "DatasetVaultServiceMixin",
    "EvaluationService",
    "EvaluationServiceMixin",
    "ModelRoutingService",
    "ModelRoutingServiceMixin",
    "MonitorAnalyticsService",
    "MonitorAnalyticsServiceMixin",
    "PipelineControlService",
    "PipelineServiceMixin",
    "ServiceContainer",
    "ServiceContext",
    "TrainingObservabilityMixin",
    "TrainingObservabilityService",
    "TrainingService",
    "TrainingServiceMixin",
    "VideoSessionService",
    "VideoSessionServiceMixin",
    "_SCALE_TO_SHORT",
    "_SCALE_TO_YOLO",
    "subprocess",
]
