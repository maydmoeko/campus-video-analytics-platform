"""Video capture interfaces and OpenCV readers."""

from video_analytics.capture.video_source import (
    FramePacket,
    IterableFrameSource,
    OpenCVVideoSource,
)

__all__ = [
    "FramePacket",
    "IterableFrameSource",
    "OpenCVVideoSource",
]

