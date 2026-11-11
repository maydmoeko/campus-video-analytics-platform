"""Video capture sources for recorded `.mp4` files, RTSP streams, and in-memory iterables."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import cv2
import numpy as np

from video_analytics.common.security import decrypt_if_encrypted


@dataclass(frozen=True)
class FramePacket:
    """Single decoded video frame with monotonic index and media timestamp."""

    frame_index: int
    video_time_s: float
    frame: np.ndarray
    width: int
    height: int


class IterableFrameSource:
    """Deterministic frame source backed by an in-memory iterable (for unit/integration tests)."""

    def __init__(self, frames: Iterable[np.ndarray], *, fps: float = 25.0) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")
        self._frames = list(frames)
        self.fps = float(fps)

    def __enter__(self) -> IterableFrameSource:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        return None

    def close(self) -> None:
        return None

    def __iter__(self) -> Iterator[FramePacket]:
        for idx, frame in enumerate(self._frames):
            h, w = frame.shape[:2]
            yield FramePacket(
                frame_index=idx,
                video_time_s=idx / self.fps,
                frame=frame,
                width=int(w),
                height=int(h),
            )


def _inject_rtsp_credentials_in_memory(uri: str) -> str:
    """Attach CAMERA_RTSP_USER / CAMERA_RTSP_PASSWORD strictly in memory if needed."""
    if not uri.lower().startswith("rtsp://"):
        return uri
    parts = urlsplit(uri)
    if "@" in parts.netloc:
        return uri

    user = os.environ.get("CAMERA_RTSP_USER", "").strip()
    raw_pw = os.environ.get("CAMERA_RTSP_PASSWORD", "").strip()
    if not user or not raw_pw:
        return uri

    pw = decrypt_if_encrypted(raw_pw)
    auth = f"{quote(user, safe='')}:{quote(pw, safe='')}"
    return urlunsplit((parts.scheme, f"{auth}@{parts.netloc}", parts.path, parts.query, parts.fragment))


class OpenCVVideoSource:
    """Context-managed OpenCV `VideoCapture` reader for `.mp4` files and RTSP streams."""

    def __init__(
        self,
        source: str | Path,
        *,
        fallback_fps: float = 25.0,
        max_frames: int | None = None,
    ) -> None:
        self._raw_source = str(source)
        self._is_rtsp = self._raw_source.lower().startswith("rtsp://")
        if not self._is_rtsp and not Path(source).is_file():
            raise FileNotFoundError(f"Video file not found: {source}")
        self._fallback_fps = float(fallback_fps)
        self._max_frames = max_frames
        self._cap: cv2.VideoCapture | None = None
        self.fps: float = float(fallback_fps)

    def open(self) -> OpenCVVideoSource:
        if self._cap is None:
            effective_uri = (
                _inject_rtsp_credentials_in_memory(self._raw_source)
                if self._is_rtsp
                else self._raw_source
            )
            cap = cv2.VideoCapture(effective_uri)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError("Failed to open video source with OpenCV.")
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.fps = native_fps if 0.0 < native_fps <= 240.0 else self._fallback_fps
            self._cap = cap
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> OpenCVVideoSource:
        return self.open()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __iter__(self) -> Iterator[FramePacket]:
        self.open()
        assert self._cap is not None
        frame_idx = 0
        try:
            while True:
                if self._max_frames is not None and frame_idx >= self._max_frames:
                    break
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    break
                h, w = frame.shape[:2]
                yield FramePacket(
                    frame_index=frame_idx,
                    video_time_s=frame_idx / self.fps,
                    frame=frame,
                    width=int(w),
                    height=int(h),
                )
                frame_idx += 1
        finally:
            self.close()

