"""YOLOv8 FP32 object detection interfaces, photometric conditioning, and Campus6 mapping."""

from video_analytics.detection.photometric import (
    PhotometricPreconditioner,
    filter_detections_by_roi_and_geometry,
)
from video_analytics.detection.yolo_detector import (
    Detection,
    DetectorProtocol,
    YOLODetector,
)

__all__ = [
    "Detection",
    "DetectorProtocol",
    "PhotometricPreconditioner",
    "YOLODetector",
    "filter_detections_by_roi_and_geometry",
]
