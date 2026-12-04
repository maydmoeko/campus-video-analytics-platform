"""Domain-split SQLAlchemy 2.0 ORM models package (`[REQ-011-01]`).

Submodules:
  * `base.py`: `Base`, `UTCDateTime`, `utcnow`, mixins, portable types, `v_count_validations` SQL
  * `rbac.py`: Domain 0 (`Role`, `User`)
  * `operations.py`: Domain 1 (`EdgeDevice`, `ObjectClass`, `Camera`, `ModelVersion`, `CountingLine`, `PipelineRun`, `Track`, `DetectionEvent`)
  * `datasets.py`: Domain 2 (`VideoSession`, `VideoClip`, `Dataset`, `Annotator`, `AnnotationTask`, `DatasetSplit`)
  * `experiments.py`: Domain 3 (`TrainingJob`, `HardwareConfig`, `EvaluationRun`, `EvaluationMetricByClass`, `CountValidation`)
"""

from __future__ import annotations

from video_analytics.storage.models.base import (
    Base,
    BigIntPK,
    COUNT_VALIDATIONS_VIEW_SQL,
    CreatedMixin,
    InetType,
    JSONType,
    SoftDeleteMixin,
    TimestampMixin,
    UTCDateTime,
    _is_relative_path,
    _require_relative_or_none,
    utcnow,
)
from video_analytics.storage.models.datasets import (
    AnnotationTask,
    Annotator,
    Dataset,
    DatasetSplit,
    VideoClip,
    VideoSession,
)
from video_analytics.storage.models.experiments import (
    CountValidation,
    EvaluationMetricByClass,
    EvaluationRun,
    HardwareConfig,
    TrainingJob,
)
from video_analytics.storage.models.operations import (
    Camera,
    CountingLine,
    DetectionEvent,
    EdgeDevice,
    ModelVersion,
    ObjectClass,
    PipelineRun,
    Track,
)
from video_analytics.storage.models.rbac import Role, User

__all__ = [
    "AnnotationTask",
    "Annotator",
    "Base",
    "BigIntPK",
    "COUNT_VALIDATIONS_VIEW_SQL",
    "Camera",
    "CountValidation",
    "CountingLine",
    "CreatedMixin",
    "Dataset",
    "DatasetSplit",
    "DetectionEvent",
    "EdgeDevice",
    "EvaluationMetricByClass",
    "EvaluationRun",
    "HardwareConfig",
    "InetType",
    "JSONType",
    "ModelVersion",
    "ObjectClass",
    "PipelineRun",
    "Role",
    "SoftDeleteMixin",
    "TimestampMixin",
    "Track",
    "TrainingJob",
    "UTCDateTime",
    "User",
    "VideoClip",
    "VideoSession",
    "_is_relative_path",
    "_require_relative_or_none",
    "utcnow",
]
