"""Modular service package powering the Campus Video Analytics Flask dashboard."""

from __future__ import annotations

import subprocess

from video_analytics.dashboard.services.admin_service import AdminOpsServiceMixin
from video_analytics.dashboard.services.cvat_service import CvatAnnotationServiceMixin
from video_analytics.dashboard.services.dataset_service import DatasetVaultServiceMixin
from video_analytics.dashboard.services.evaluation_service import EvaluationServiceMixin
from video_analytics.dashboard.services.monitor_service import MonitorAnalyticsServiceMixin
from video_analytics.dashboard.services.pipeline_service import PipelineServiceMixin
from video_analytics.dashboard.services.routing_service import ModelRoutingServiceMixin
from video_analytics.dashboard.services.runtime import DashboardRuntime
from video_analytics.dashboard.services.session_service import VideoSessionServiceMixin
from video_analytics.dashboard.services.training_service import (
    TrainingServiceMixin,
    _SCALE_TO_SHORT,
    _SCALE_TO_YOLO,
)

__all__ = [
    "AdminOpsServiceMixin",
    "CvatAnnotationServiceMixin",
    "DashboardRuntime",
    "DatasetVaultServiceMixin",
    "EvaluationServiceMixin",
    "ModelRoutingServiceMixin",
    "MonitorAnalyticsServiceMixin",
    "PipelineServiceMixin",
    "TrainingServiceMixin",
    "VideoSessionServiceMixin",
    "_SCALE_TO_SHORT",
    "_SCALE_TO_YOLO",
    "subprocess",
]
