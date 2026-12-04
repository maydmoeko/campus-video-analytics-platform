"""Video capture sources for recorded video files, RTSP/HTTP streams, webcams, and live ring buffers."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import ipaddress
import os
from pathlib import Path
import re
import socket
import sys
import threading
from urllib.parse import quote, urlsplit, urlunsplit

import cv2
import numpy as np

from video_analytics.common.config import ConfigValidationError
from video_analytics.common.paths import get_repo_root, read_dotenv_values
from video_analytics.common.security import decrypt_if_encrypted

VALID_VIDEO_FILE_EXTS: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")
_BLOCKED_METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata",
    "instance-data",
}
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_stream_env_vars(
    uri: str,
    *,
    extra_env: Mapping[str, str | None] | None = None,
) -> str:
    """Expand `${VAR:-default}` placeholders in camera URIs without hardcoding IPs."""
    if "${" not in uri:
        return uri

    def _sub(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2) or ""
        val = os.environ.get(var_name, "").strip()
        if not val and extra_env is not None:
            val = str(extra_env.get(var_name) or "").strip()
        return val if val else default_val

    return _ENV_VAR_RE.sub(_sub, uri)


def _load_camera_allowlists(
    *,
    allowed_hosts: set[str] | None = None,
    allowed_cidrs: tuple[ipaddress._BaseNetwork, ...] | None = None,
    extra_env: Mapping[str, str | None] | None = None,
) -> tuple[set[str], tuple[ipaddress._BaseNetwork, ...]]:
    """Load optional env-driven host/CIDR allowlists (`CAMERA_ALLOWED_HOSTS`, `CAMERA_ALLOWED_CIDRS`)."""
    if allowed_hosts is None:
        raw_hosts = os.environ.get("CAMERA_ALLOWED_HOSTS", "").strip()
        if not raw_hosts and extra_env is not None:
            raw_hosts = str(extra_env.get("CAMERA_ALLOWED_HOSTS") or "").strip()
        parsed_hosts = {h.strip().lower() for h in raw_hosts.split(",") if h.strip()}
    else:
        parsed_hosts = {h.strip().lower() for h in allowed_hosts if h.strip()}

    if allowed_cidrs is None:
        raw_cidrs = os.environ.get("CAMERA_ALLOWED_CIDRS", "").strip()
        if not raw_cidrs and extra_env is not None:
            raw_cidrs = str(extra_env.get("CAMERA_ALLOWED_CIDRS") or "").strip()
        parsed_nets: list[ipaddress._BaseNetwork] = []
        for token in raw_cidrs.split(","):
            clean_cidr = token.strip()
            if not clean_cidr:
                continue
            try:
                parsed_nets.append(ipaddress.ip_network(clean_cidr, strict=False))
            except ValueError as exc:
                raise ConfigValidationError(
                    f"Invalid CIDR in CAMERA_ALLOWED_CIDRS: {clean_cidr!r}"
                ) from exc
        parsed_cidrs = tuple(parsed_nets)
    else:
        parsed_cidrs = tuple(allowed_cidrs)

    return parsed_hosts, parsed_cidrs


def _check_resolved_ip_allowed(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    host: str,
    allow_loopback_http: bool,
    allowed_hosts: set[str],
    allowed_cidrs: tuple[ipaddress._BaseNetwork, ...],
) -> None:
    """Validate an IP address against SSRF metadata/loopback policies and optional CIDR allowlists."""
    if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast or ip_obj.is_reserved:
        raise ConfigValidationError(
            f"Blocked link-local/unspecified stream IP address: {ip_obj}"
        )
    if ip_obj.is_loopback and not allow_loopback_http:
        raise ConfigValidationError(
            f"Loopback HTTP stream IP {ip_obj} is blocked by SSRF policy."
        )
    if (allowed_hosts or allowed_cidrs) and host not in allowed_hosts:
        if not any(ip_obj in net for net in allowed_cidrs):
            raise ConfigValidationError(
                f"Stream target {host!r} ({ip_obj}) is not in configured CAMERA_ALLOWED_HOSTS/CIDRS."
            )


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


def _inject_rtsp_credentials_in_memory(
    uri: str,
    *,
    extra_env: Mapping[str, str | None] | None = None,
    env_file: Path | None = None,
) -> str:
    """Attach CAMERA_RTSP_USER / CAMERA_RTSP_PASSWORD strictly in memory if needed."""
    if not uri.lower().startswith("rtsp://"):
        return uri
    parts = urlsplit(uri)
    if "@" in parts.netloc:
        return uri

    user = os.environ.get("CAMERA_RTSP_USER", "").strip() or (
        str(extra_env.get("CAMERA_RTSP_USER") or "").strip() if extra_env is not None else ""
    )
    raw_pw = os.environ.get("CAMERA_RTSP_PASSWORD", "").strip() or (
        str(extra_env.get("CAMERA_RTSP_PASSWORD") or "").strip() if extra_env is not None else ""
    )
    if not user or not raw_pw:
        return uri

    pw = decrypt_if_encrypted(raw_pw, env_file=env_file)
    auth = f"{quote(user, safe='')}:{quote(pw, safe='')}"
    return urlunsplit(
        (parts.scheme, f"{auth}@{parts.netloc}", parts.path, parts.query, parts.fragment)
    )


def _validate_http_stream_host(
    uri: str,
    *,
    allow_loopback_http: bool = False,
    allowed_hosts: set[str] | None = None,
    allowed_cidrs: tuple[ipaddress._BaseNetwork, ...] | None = None,
    extra_env: Mapping[str, str | None] | None = None,
) -> None:
    """Block SSRF across metadata hosts, resolved DNS targets, and optional env CIDR allowlists."""
    parts = urlsplit(uri)
    host = (parts.hostname or "").strip().lower()
    if not host or host.startswith("change_me"):
        raise ConfigValidationError("Stream URL must include a valid configured camera host or IP.")
    if (
        host in _BLOCKED_METADATA_HOSTS
        or host.endswith(".internal")
        or host.endswith(".localhost")
    ):
        raise ConfigValidationError(f"Blocked metadata stream host: {host!r}")
    if host == "localhost" and not allow_loopback_http:
        raise ConfigValidationError(
            "Loopback HTTP stream host 'localhost' is blocked by SSRF policy."
        )

    eff_hosts, eff_cidrs = _load_camera_allowlists(
        allowed_hosts=allowed_hosts,
        allowed_cidrs=allowed_cidrs,
        extra_env=extra_env,
    )

    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        _check_resolved_ip_allowed(
            literal_ip,
            host=host,
            allow_loopback_http=allow_loopback_http,
            allowed_hosts=eff_hosts,
            allowed_cidrs=eff_cidrs,
        )
        return

    port = parts.port or (443 if parts.scheme.lower() == "https" else 554 if parts.scheme.lower() == "rtsp" else 80)
    try:
        addr_info = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ConfigValidationError(
            f"Could not resolve stream host {host!r} for SSRF verification."
        ) from exc

    resolved_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for entry in addr_info:
        raw_ip = str(entry[4][0]).split("%", 1)[0]
        try:
            resolved_ips.append(ipaddress.ip_address(raw_ip))
        except ValueError:
            continue

    if not resolved_ips:
        raise ConfigValidationError(
            f"Stream host {host!r} resolved no valid IP addresses."
        )

    for resolved_ip in resolved_ips:
        _check_resolved_ip_allowed(
            resolved_ip,
            host=host,
            allow_loopback_http=allow_loopback_http,
            allowed_hosts=eff_hosts,
            allowed_cidrs=eff_cidrs,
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
        env_anchor = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
        env_file = env_anchor / ".env"
        extra_env = read_dotenv_values(env_file)
        expanded = _expand_stream_env_vars(clean, extra_env=extra_env)
        _validate_http_stream_host(
            expanded,
            allow_loopback_http=allow_loopback_http,
            extra_env=extra_env,
        )
        return CaptureTarget(
            kind="rtsp",
            open_arg=_inject_rtsp_credentials_in_memory(
                expanded, extra_env=extra_env, env_file=env_file
            ),
            source_uri=expanded,
            is_live=True,
        )

    if lower.startswith(("http://", "https://")):
        env_anchor = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
        extra_env = read_dotenv_values(env_anchor / ".env")
        expanded = _expand_stream_env_vars(clean, extra_env=extra_env)
        _validate_http_stream_host(
            expanded,
            allow_loopback_http=allow_loopback_http,
            extra_env=extra_env,
        )
        return CaptureTarget(
            kind="http_stream",
            open_arg=expanded,
            source_uri=expanded,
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
        repo_root: Path | None = None,
    ) -> None:
        self._target = parse_capture_target(
            source,
            repo_root=repo_root,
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
