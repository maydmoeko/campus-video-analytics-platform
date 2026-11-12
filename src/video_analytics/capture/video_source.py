"""Video capture sources for recorded video files, RTSP/HTTP streams, webcams, and live ring buffers."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import ipaddress
import os
from pathlib import Path
import sys
import threading
from urllib.parse import quote, urlsplit, urlunsplit

import cv2
import numpy as np

from video_analytics.common.config import ConfigValidationError
from video_analytics.common.security import decrypt_if_encrypted

VALID_VIDEO_FILE_EXTS: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")
_BLOCKED_METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata",
    "instance-data",
}


@dataclass(frozen=True)
class FramePacket:
    """Single decoded video frame with monotonic index and media timestamp."""

    frame_index: int
    video_time_s: float
    frame: np.ndarray
    width: int
    height: int


@dataclass(frozen=True)
class CaptureTarget:
    """Validated capture target across local files, RTSP, LAN phone HTTP, and USB webcams."""

    kind: str  # "file" | "rtsp" | "http_stream" | "webcam"
    open_arg: str | int
    source_uri: str
    is_live: bool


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
    return urlunsplit(
        (parts.scheme, f"{auth}@{parts.netloc}", parts.path, parts.query, parts.fragment)
    )


def _validate_http_stream_host(uri: str, *, allow_loopback_http: bool = False) -> None:
    """Block SSRF against cloud link-local metadata (`169.254.0.0/16`) and loopback hosts."""
    parts = urlsplit(uri)
    host = (parts.hostname or "").strip().lower()
    if not host:
        raise ConfigValidationError("HTTP stream URL must include a valid host.")
    if host in _BLOCKED_METADATA_HOSTS or host.endswith(".internal"):
        raise ConfigValidationError(f"Blocked metadata stream host: {host!r}")
    if host == "localhost" and not allow_loopback_http:
        raise ConfigValidationError(
            "Loopback HTTP stream host 'localhost' is blocked by SSRF policy."
        )

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        return

    if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast:
        raise ConfigValidationError(
            f"Blocked link-local/unspecified stream IP address: {host}"
        )
    if ip_obj.is_loopback and not allow_loopback_http:
        raise ConfigValidationError(
            f"Loopback HTTP stream IP {host} is blocked by SSRF policy."
        )


def parse_capture_target(
    raw_source: str | Path | int,
    *,
    repo_root: Path | None = None,
    allow_loopback_http: bool = False,
) -> CaptureTarget:
    """Resolve and validate a universal video source (`file`, `rtsp`, `http_stream`, `webcam`)."""
    if isinstance(raw_source, int):
        if not (0 <= raw_source <= 9):
            raise ConfigValidationError(f"Webcam index out of range (0..9): {raw_source}")
        return CaptureTarget(
            kind="webcam",
            open_arg=int(raw_source),
            source_uri=f"webcam:{raw_source}",
            is_live=True,
        )

    clean = str(raw_source or "").strip()
    if not clean:
        raise ConfigValidationError("video_source must not be empty.")

    lower = clean.lower()
    if clean.isdigit():
        idx = int(clean)
        if not (0 <= idx <= 9):
            raise ConfigValidationError(f"Webcam index out of range (0..9): {idx}")
        return CaptureTarget(
            kind="webcam",
            open_arg=idx,
            source_uri=f"webcam:{idx}",
            is_live=True,
        )

    if lower.startswith("webcam:"):
        idx_str = clean.split(":", 1)[1].strip()
        if not idx_str.isdigit():
            raise ConfigValidationError(f"Invalid webcam source syntax: {clean!r}")
        idx = int(idx_str)
        if not (0 <= idx <= 9):
            raise ConfigValidationError(f"Webcam index out of range (0..9): {idx}")
        return CaptureTarget(
            kind="webcam",
            open_arg=idx,
            source_uri=f"webcam:{idx}",
            is_live=True,
        )

    if lower.startswith("rtsp://"):
        parts = urlsplit(clean)
        if not parts.hostname:
            raise ConfigValidationError("RTSP URL must include a valid camera hostname or IP.")
        return CaptureTarget(
            kind="rtsp",
            open_arg=_inject_rtsp_credentials_in_memory(clean),
            source_uri=clean,
            is_live=True,
        )

    if lower.startswith(("http://", "https://")):
        _validate_http_stream_host(clean, allow_loopback_http=allow_loopback_http)
        return CaptureTarget(
            kind="http_stream",
            open_arg=clean,
            source_uri=clean,
            is_live=True,
        )

    if repo_root is not None:
        root_resolved = Path(repo_root).resolve()
        candidate = (root_resolved / clean).resolve()
        try:
            rel_posix = candidate.relative_to(root_resolved).as_posix()
        except ValueError as exc:
            raise ConfigValidationError(
                "Video path must reside inside the repository directory."
            ) from exc
        if candidate.suffix.lower() not in VALID_VIDEO_FILE_EXTS:
            raise ConfigValidationError(
                f"Unsupported video extension {candidate.suffix!r}; expected {VALID_VIDEO_FILE_EXTS}."
            )
        if not candidate.is_file():
            raise FileNotFoundError(f"Video file not found: {rel_posix}")
        return CaptureTarget(
            kind="file",
            open_arg=str(candidate),
            source_uri=rel_posix,
            is_live=False,
        )

    local_path = Path(clean)
    if not local_path.is_file():
        raise FileNotFoundError(f"Video file not found: {clean}")
    return CaptureTarget(
        kind="file",
        open_arg=str(local_path),
        source_uri=clean,
        is_live=False,
    )


class OpenCVVideoSource:
    """Context-managed OpenCV `VideoCapture` reader for files, RTSP, phone HTTP, and webcams."""

    def __init__(
        self,
        source: str | Path | int,
        *,
        fallback_fps: float = 25.0,
        max_frames: int | None = None,
        allow_loopback_http: bool = False,
    ) -> None:
        self._target = parse_capture_target(
            source,
            repo_root=None,
            allow_loopback_http=allow_loopback_http,
        )
        self._fallback_fps = float(fallback_fps)
        self._max_frames = max_frames
        self._cap: cv2.VideoCapture | None = None
        self.fps: float = float(fallback_fps)

    def open(self) -> OpenCVVideoSource:
        if self._cap is None:
            arg = self._target.open_arg
            if isinstance(arg, int) and sys.platform.startswith("win"):
                cap = cv2.VideoCapture(arg, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(arg)
            else:
                cap = cv2.VideoCapture(arg)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(
                    f"Failed to open video source ({self._target.kind}) with OpenCV."
                )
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


class LatestFrameVideoSource:
    """Zero-lag `maxsize=1` latest-frame ring buffer for live CCTV / Webcam / Phone streaming."""

    def __init__(self, inner_source: Iterable[FramePacket]) -> None:
        self._inner = inner_source
        self.fps: float = float(getattr(inner_source, "fps", 25.0))
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._latest: FramePacket | None = None
        self._latest_seq: int = 0
        self._consumed_seq: int = 0
        self._done: bool = False
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None

    def _reader_loop(self) -> None:
        try:
            for pkt in self._inner:
                if self._stop_event.is_set():
                    break
                with self._cond:
                    self._latest = pkt
                    self._latest_seq += 1
                    self.fps = float(getattr(self._inner, "fps", self.fps))
                    self._cond.notify_all()
        except BaseException as exc:
            with self._cond:
                self._error = exc
                self._done = True
                self._cond.notify_all()
            return
        finally:
            close_fn = getattr(self._inner, "close", None)
            if callable(close_fn):
                close_fn()

        with self._cond:
            self._done = True
            self._cond.notify_all()

    def open(self) -> LatestFrameVideoSource:
        if self._thread is None:
            open_fn = getattr(self._inner, "open", None)
            if callable(open_fn):
                open_fn()
                self.fps = float(getattr(self._inner, "fps", self.fps))
            t = threading.Thread(
                target=self._reader_loop, name="cva-latest-frame-reader", daemon=True
            )
            self._thread = t
            t.start()
        return self

    def close(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        close_fn = getattr(self._inner, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> LatestFrameVideoSource:
        return self.open()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __iter__(self) -> Iterator[FramePacket]:
        self.open()
        try:
            while not self._stop_event.is_set():
                with self._cond:
                    while (
                        self._latest_seq == self._consumed_seq
                        and not self._done
                        and not self._stop_event.is_set()
                    ):
                        self._cond.wait(timeout=0.5)
                    if self._error is not None:
                        raise self._error
                    if self._latest_seq > self._consumed_seq and self._latest is not None:
                        pkt = self._latest
                        self._consumed_seq = self._latest_seq
                    else:
                        break
                yield pkt
        finally:
            self.close()
