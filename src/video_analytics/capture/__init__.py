"""Video capture interfaces, multi-source target resolver, and zero-lag ring buffers."""

from video_analytics.capture.timestamps import parse_recorded_timestamp
from video_analytics.capture.video_source import (
    VALID_VIDEO_FILE_EXTS,
    CaptureTarget,
    FramePacket,
    IterableFrameSource,
    LatestFrameVideoSource,
    OpenCVVideoSource,
    parse_capture_target,
)

__all__ = [
    "CaptureTarget",
    "FramePacket",
    "IterableFrameSource",
    "LatestFrameVideoSource",
    "OpenCVVideoSource",
    "VALID_VIDEO_FILE_EXTS",
    "parse_capture_target",
    "parse_recorded_timestamp",
]
