"""End-to-end PipelineOrchestrator (`[REQ-CVA-09]`) with singleton model lifecycle and MJPEG HUD.

Connects `capture -> detection -> tracking -> counting -> storage` with:
  * Singleton detector reuse across frames (zero weight reloads per frame)
  * Write-on-crossing / track-closure DB persistence (< 1 ms amortized DB I/O)
  * OpenCV Dark-SOC HUD overlay (virtual gate line, `#ID class conf` pills, IN/OUT/FPS banner)
  * Thread-safe `PipelineSnapshot` (`threading.Lock`) with JPEG bytes for Phase 4 `/video_feed`
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.capture.video_source import FramePacket
from video_analytics.common.config import (
    EXPECTED_CAMPUS_CLASSES,
    CountingLineSpec,
    load_counting_lines_config,
)
from video_analytics.common.paths import get_repo_root
from video_analytics.counting.virtual_line import CrossingEvent, VirtualLineCounter
from video_analytics.detection.photometric import (
    PhotometricPreconditioner,
    filter_detections_by_roi_and_geometry,
)
from video_analytics.detection.yolo_detector import (
    Detection,
    DetectorProtocol,
    YOLODetector,
    invoke_detector,
)
from video_analytics.storage.models import CountingLine, utcnow
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import session_scope
from video_analytics.tracking.bytetrack_wrapper import ByteTrackerWrapper, TrackedObject

# BGR palette for Campus 6 classes (0..5)
_CLASS_BGR_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (80, 220, 100),   # person: emerald green
    1: (255, 200, 50),   # bicycle: sky blue
    2: (60, 170, 255),   # car: warm amber
    3: (220, 100, 255),  # motorcycle: magenta
    4: (50, 230, 255),   # bus: gold yellow
    5: (90, 90, 255),    # truck: coral red
}


@dataclass(frozen=True)
class RecentCrossing:
    """Immutable crossing feed item exposed in `PipelineSnapshot` for `/api/stats`."""

    event_id: int | None
    line_id: int
    line_name: str
    tracker_track_id: int
    class_id: int
    class_name: str
    direction: str
    frame_index: int
    video_time_s: float
    event_timestamp: datetime
    confidence: float


@dataclass(frozen=True)
class PipelineSnapshot:
    """Thread-safe immutable snapshot of live pipeline telemetry and latest JPEG frame."""

    run_id: int | None
    camera_id: int
    camera_name: str
    source_uri: str
    status: str  # 'idle' | 'running' | 'completed' | 'stopped' | 'failed'
    frame_index: int
    fps: float
    inference_ms: float
    active_tracks_count: int
    total_in: int
    total_out: int
    active_inside: int
    counts_by_class: dict[str, dict[str, int]]
    recent_events: tuple[RecentCrossing, ...]
    latest_jpeg: bytes | None
    updated_at: datetime
    active_tracks: tuple[dict[str, Any], ...] = ()
    last_error: str | None = None


@dataclass(frozen=True)
class FrameProcessResult:
    """Per-frame output returned by `PipelineOrchestrator.process_frame`."""

    frame_index: int
    video_time_s: float
    detections: tuple[Detection, ...]
    active_tracks: tuple[TrackedObject, ...]
    crossing_events: tuple[CrossingEvent, ...]
    annotated_frame: np.ndarray
    inference_ms: float
    fps: float


def _parse_point(raw_pt: Any) -> tuple[int, int]:
    if isinstance(raw_pt, dict):
        return (int(raw_pt["x"]), int(raw_pt["y"]))
    if isinstance(raw_pt, (list, tuple)) and len(raw_pt) == 2:
        return (int(raw_pt[0]), int(raw_pt[1]))
    raise ValueError(f"Invalid counting line point specification: {raw_pt!r}")


def _resolve_yaml_line_params(
    line_name: str,
    repo_root: Path | None = None,
) -> tuple[str, float, int]:
    """Lookup `(anchor_mode, hysteresis_px, confirm_frames)` from `configs/counting_lines.yaml` (`[REQ-018-03]`)."""
    eff_root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    yaml_path = eff_root / "configs" / "counting_lines.yaml"
    if not yaml_path.is_file():
        return ("centroid", 0.0, 1)
    try:
        cams = load_counting_lines_config(yaml_path)
    except Exception:
        return ("centroid", 0.0, 1)
    fallback: tuple[str, float, int] | None = None
    for cam_cfg in cams.values():
        for spec in cam_cfg.lines:
            params = (
                str(spec.anchor_mode),
                float(spec.hysteresis_px),
                int(spec.confirm_frames),
            )
            if fallback is None:
                fallback = params
            if spec.name == line_name:
                return params
    return fallback if fallback is not None else ("centroid", 0.0, 1)


def counting_line_row_to_spec(
    row: CountingLine,
    *,
    repo_root: Path | None = None,
    anchor_mode: str | None = None,
    hysteresis_px: float | None = None,
    confirm_frames: int | None = None,
) -> CountingLineSpec:
    """Convert an ORM `CountingLine` row into a `CountingLineSpec` with YAML counting params (`[REQ-018-03]`)."""
    if not row.coordinates or len(row.coordinates) != 2:
        raise ValueError(f"CountingLine {row.name!r} must define 2 endpoints.")
    p1 = _parse_point(row.coordinates[0])
    p2 = _parse_point(row.coordinates[1])
    yaml_anchor, yaml_hyst, yaml_confirm = _resolve_yaml_line_params(
        str(row.name), repo_root=repo_root
    )
    return CountingLineSpec(
        line_id=row.line_id,
        name=row.name,
        frame_width=int(row.frame_width),
        frame_height=int(row.frame_height),
        coordinates=(p1, p2),
        in_direction=str(row.in_direction),
        anchor_mode=str(anchor_mode if anchor_mode is not None else yaml_anchor),
        hysteresis_px=float(hysteresis_px if hysteresis_px is not None else yaml_hyst),
        confirm_frames=int(confirm_frames if confirm_frames is not None else yaml_confirm),
    )


def normalize_source_uri(source: str | Path, *, repo_root: Path | None = None) -> str:
    """Normalize a source path/URI to satisfy `ck_pipeline_runs_source_uri_relative`.

    * `rtsp://...` -> `'rtsp'` (never stores credentials or scheme colons in `pipeline_runs`)
    * Relative path without `:` or leading `/` -> POSIX relative path
    * Path inside `repo_root` -> POSIX path relative to `repo_root`
    * External filesystem path (e.g. `tmp_path` on another drive) -> `'external/<filename>'`
    """
    raw = str(source).strip()
    if not raw:
        raise ValueError("source_uri must not be empty.")
    if raw.lower().startswith("rtsp://") or raw.lower() == "rtsp":
        return "rtsp"

    posix_candidate = raw.replace("\\", "/")
    while posix_candidate.startswith("./"):
        posix_candidate = posix_candidate[2:]
    if (
        posix_candidate
        and not posix_candidate.startswith("/")
        and ":" not in posix_candidate
    ):
        return posix_candidate

    root = (repo_root or get_repo_root()).resolve()
    try:
        resolved = Path(raw).resolve()
        rel = resolved.relative_to(root).as_posix()
        if rel and rel != ".":
            return rel
    except (OSError, ValueError):
        pass

    safe_name = Path(raw).name or "video_source.mp4"
    return f"external/{safe_name}"


def draw_analytics_hud(
    frame: np.ndarray,
    *,
    tracks: Iterable[TrackedObject],
    counter: VirtualLineCounter,
    crossing_events: Iterable[CrossingEvent] = (),
    camera_name: str = "gate_a_cam_01",
    fps: float = 0.0,
    inference_ms: float = 0.0,
) -> np.ndarray:
    """Render Dark-SOC bounding boxes, track IDs, virtual counting lines, and telemetry HUD."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    crossed_line_ids = {ev.line_id for ev in crossing_events}

    # 1. Virtual counting lines (amber normal, bright green flash on crossing frame)
    for spec in counter.lines:
        assert spec.line_id is not None
        (x1, y1), (x2, y2) = counter.scaled_endpoints(spec.line_id, frame_size=(w, h))
        pt1 = (int(round(x1)), int(round(y1)))
        pt2 = (int(round(x2)), int(round(y2)))
        line_color = (80, 255, 120) if spec.line_id in crossed_line_ids else (0, 210, 255)
        thickness = 4 if spec.line_id in crossed_line_ids else 2
        cv2.line(canvas, pt1, pt2, line_color, thickness, cv2.LINE_AA)
        cv2.circle(canvas, pt1, 5, line_color, -1, cv2.LINE_AA)
        cv2.circle(canvas, pt2, 5, line_color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{spec.name} ({spec.in_direction})",
            (pt1[0] + 6, max(22, pt1[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            line_color,
            1,
            cv2.LINE_AA,
        )

    # 2. Active tracked objects (bounding box + centroid + `#ID class conf` label)
    for trk in tracks:
        bx1, by1, bx2, by2 = (int(round(v)) for v in trk.bbox_xyxy)
        cx, cy = (int(round(trk.centroid[0])), int(round(trk.centroid[1])))
        color = _CLASS_BGR_PALETTE.get(trk.class_id, (200, 200, 200))
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)
        cv2.circle(canvas, (cx, cy), 4, color, -1, cv2.LINE_AA)

        label = f"#{trk.tracker_track_id} {trk.class_name} {trk.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ly2 = max(th + 8, by1)
        ly1 = ly2 - th - 6
        cv2.rectangle(canvas, (bx1, ly1), (bx1 + tw + 8, ly2), color, -1)
        cv2.putText(
            canvas,
            label,
            (bx1 + 4, ly2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 18, 24),
            1,
            cv2.LINE_AA,
        )

    # 3. Semi-transparent top telemetry banner
    summary = counter.get_summary()
    banner_h = min(40, h)
    overlay = canvas[:banner_h, :].copy()
    cv2.rectangle(canvas, (0, 0), (w, banner_h), (18, 22, 30), -1)
    cv2.addWeighted(canvas[:banner_h, :], 0.78, overlay, 0.22, 0.0, canvas[:banner_h, :])

    hud_text = (
        f"CAM: {camera_name}  |  IN: {summary.total_in}  |  OUT: {summary.total_out}  "
        f"|  INSIDE: {summary.active_inside}  |  FPS: {fps:.1f} ({inference_ms:.1f} ms)"
    )
    cv2.putText(
        canvas,
        hud_text,
        (12, min(26, banner_h - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (235, 242, 250),
        1,
        cv2.LINE_AA,
    )
    return canvas


class PipelineOrchestrator:
    """Thread-safe orchestrator executing `decode -> detect -> track -> count -> store`."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        camera_id: int,
        detector_model_id: int,
        tracker_model_id: int | None = None,
        detector: DetectorProtocol | None = None,
        tracker: ByteTrackerWrapper | None = None,
        counter: VirtualLineCounter | None = None,
        photometric: PhotometricPreconditioner | None = None,
        roi_polygon_norm: tuple[tuple[float, float], ...] = (),
        min_box_area_px: float = 0.0,
        max_aspect_ratio: float = 0.0,
        min_track_frames: int = 2,
        camera_name: str | None = None,
        encode_jpeg: bool = True,
        jpeg_quality: int = 80,
        max_recent_events: int = 25,
        repo_root: Path | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.camera_id = camera_id
        self.detector_model_id = detector_model_id
        self.tracker_model_id = tracker_model_id
        self._repo_root = repo_root or get_repo_root()

        resolved_cam_name, db_line_specs = self._load_camera_and_lines(camera_id)
        self.camera_name = camera_name or resolved_cam_name

        # Singleton detector, tracker, photometric preconditioner, and counter reused across frames
        self.detector: DetectorProtocol = detector or YOLODetector(repo_root=self._repo_root)
        self.tracker: ByteTrackerWrapper = tracker or ByteTrackerWrapper()
        self.photometric: PhotometricPreconditioner | None = photometric
        self.roi_polygon_norm = tuple(roi_polygon_norm)
        self.min_box_area_px = float(min_box_area_px)
        self.max_aspect_ratio = float(max_aspect_ratio)
        self._detector_lock = threading.Lock()
        self._counter_lock = threading.Lock()
        if counter is not None:
            self.counter = counter
        else:
            if not db_line_specs:
                raise ValueError(
                    f"Camera id={camera_id} has no active counting lines in database."
                )
            self.counter = VirtualLineCounter(
                db_line_specs, min_track_frames=min_track_frames
            )

        self.encode_jpeg = bool(encode_jpeg)
        self.jpeg_quality = int(jpeg_quality)
        self._max_recent_events = max(1, int(max_recent_events))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._run_id: int | None = None
        self._source_uri: str = ""
        self._recorded_start_at: datetime = utcnow()
        # Maps ByteTrack tracker_track_id -> DB tracks.track_id for the current run
        self._persisted_track_map: dict[int, int] = {}
        self._recent_events: deque[RecentCrossing] = deque(maxlen=self._max_recent_events)
        self._ema_fps: float = 0.0
        self._last_frame_wall_t: float | None = None
        self._frames_processed: int = 0
        self._last_error: str | None = None

        self._snapshot: PipelineSnapshot = self._build_snapshot(
            status="idle",
            frame_index=0,
            fps=0.0,
            inference_ms=0.0,
            active_tracks_count=0,
            latest_jpeg=None,
        )

    def _load_camera_and_lines(
        self, camera_id: int
    ) -> tuple[str, list[CountingLineSpec]]:
        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            cam = repo.get_active_camera(camera_id)
            if cam is None:
                raise ValueError(f"Active camera_id={camera_id} not found.")
            lines = repo.list_active_counting_lines(camera_id)
            specs = [
                counting_line_row_to_spec(row, repo_root=self._repo_root)
                for row in lines
            ]
            return cam.name, specs

    def _summary_counts_dict(self) -> tuple[int, int, int, dict[str, dict[str, int]]]:
        with self._counter_lock:
            summary = self.counter.get_summary()
        by_name: dict[str, dict[str, int]] = {}
        for cid, cname in EXPECTED_CAMPUS_CLASSES.items():
            entry = summary.by_class.get(cid, {"IN": 0, "OUT": 0})
            by_name[cname] = {
                "IN": int(entry["IN"]),
                "OUT": int(entry["OUT"]),
            }
        return summary.total_in, summary.total_out, summary.active_inside, by_name

    def _build_snapshot(
        self,
        *,
        status: str,
        frame_index: int,
        fps: float,
        inference_ms: float,
        active_tracks_count: int,
        latest_jpeg: bytes | None,
        active_tracks: tuple[dict[str, Any], ...] = (),
        last_error: str | None = None,
    ) -> PipelineSnapshot:
        total_in, total_out, active_inside, counts_by_class = self._summary_counts_dict()
        return PipelineSnapshot(
            run_id=self._run_id,
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            source_uri=self._source_uri,
            status=status,
            frame_index=frame_index,
            fps=fps,
            inference_ms=inference_ms,
            active_tracks_count=active_tracks_count,
            total_in=total_in,
            total_out=total_out,
            active_inside=active_inside,
            counts_by_class=counts_by_class,
            recent_events=tuple(self._recent_events),
            latest_jpeg=latest_jpeg,
            updated_at=utcnow(),
            active_tracks=active_tracks,
            last_error=last_error if last_error is not None else self._last_error,
        )

    def get_snapshot(self) -> PipelineSnapshot:
        """Return an immutable copy of the latest pipeline telemetry and JPEG frame (< 50 us)."""
        with self._lock:
            return self._snapshot

    def request_stop(self) -> None:
        """Signal a running `run_source` loop to stop cleanly after the current frame."""
        self._stop_event.set()

    def swap_detector(
        self,
        *,
        detector: DetectorProtocol,
        detector_model_id: int,
    ) -> None:
        """Atomically promote a new certified detector into the live pipeline (`[REQ-CVA-20]`)."""
        with self._detector_lock:
            self.detector = detector
            self.detector_model_id = int(detector_model_id)

    def update_counting_lines(
        self,
        specs: Sequence[CountingLineSpec],
        *,
        preserve_counts: bool = True,
    ) -> None:
        """Atomically swap active counting line geometry without racing `process_frame` (`[REQ-015-09]`)."""
        if not specs:
            return
        with self._counter_lock:
            min_frames = getattr(self.counter, "min_track_frames", 2)
            prev_counts = (
                {cid: dict(v) for cid, v in self.counter._counts_by_class.items()}
                if preserve_counts and hasattr(self.counter, "_counts_by_class")
                else None
            )
            prev_counted = (
                set(self.counter._counted)
                if preserve_counts and hasattr(self.counter, "_counted")
                else None
            )
            next_counter = VirtualLineCounter(specs, min_track_frames=min_frames)
            if prev_counts is not None:
                for cid, dirs in prev_counts.items():
                    if cid in next_counter._counts_by_class:
                        next_counter._counts_by_class[cid]["IN"] = int(dirs.get("IN", 0))
                        next_counter._counts_by_class[cid]["OUT"] = int(dirs.get("OUT", 0))
            if prev_counted is not None:
                valid_lids = {ln.line_id for ln in next_counter.lines}
                next_counter._counted = {
                    pair for pair in prev_counted if pair[0] in valid_lids
                }
            self.counter = next_counter

    def switch_camera_context(
        self,
        *,
        camera_id: int,
        camera_name: str,
        specs: Sequence[CountingLineSpec],
    ) -> None:
        """Switch active camera context and counting lines cleanly before starting a stream."""
        with self._lock:
            self.camera_id = int(camera_id)
            self.camera_name = str(camera_name)
        self.update_counting_lines(specs, preserve_counts=False)
        with self._lock:
            self._snapshot = self._build_snapshot(
                status=self._snapshot.status,
                frame_index=self._snapshot.frame_index,
                fps=self._snapshot.fps,
                inference_ms=self._snapshot.inference_ms,
                active_tracks_count=self._snapshot.active_tracks_count,
                latest_jpeg=self._snapshot.latest_jpeg,
                active_tracks=self._snapshot.active_tracks,
            )

    def record_failure(self, error_message: str, *, source_uri: str | None = None) -> None:
        """Record a background stream/inference error in the live snapshot (`[REQ-015-01]`)."""
        msg = str(error_message or "Pipeline stream failed.").strip()
        with self._lock:
            self._last_error = msg
            if source_uri:
                self._source_uri = str(source_uri)
            self._snapshot = self._build_snapshot(
                status="failed",
                frame_index=self._snapshot.frame_index,
                fps=0.0,
                inference_ms=self._snapshot.inference_ms,
                active_tracks_count=0,
                latest_jpeg=self._snapshot.latest_jpeg,
                active_tracks=(),
                last_error=msg,
            )

    def start_run(
        self,
        *,
        source_uri: str | Path,
        recorded_start_at: datetime | None = None,
        params: dict[str, Any] | None = None,
    ) -> int:
        """Reset per-run tracker/counter state and insert a `PipelineRun(status='running')` row."""
        self._stop_event.clear()
        self.tracker.reset()
        with self._counter_lock:
            self.counter.reset()
        self._persisted_track_map.clear()
        self._recent_events.clear()
        self._ema_fps = 0.0
        self._last_frame_wall_t = None
        self._frames_processed = 0
        self._last_error = None

        norm_uri = normalize_source_uri(source_uri, repo_root=self._repo_root)
        rec_utc = (
            recorded_start_at.astimezone(timezone.utc)
            if recorded_start_at is not None and recorded_start_at.tzinfo is not None
            else (
                recorded_start_at.replace(tzinfo=timezone.utc)
                if recorded_start_at is not None
                else utcnow()
            )
        )

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            run = repo.start_pipeline_run(
                camera_id=self.camera_id,
                detector_model_id=self.detector_model_id,
                tracker_model_id=self.tracker_model_id,
                source_uri=norm_uri,
                recorded_start_at=rec_utc,
                params=params,
            )
            run_id = int(run.run_id)

        self._run_id = run_id
        self._source_uri = norm_uri
        self._recorded_start_at = rec_utc
        with self._lock:
            self._snapshot = self._build_snapshot(
                status="running",
                frame_index=0,
                fps=0.0,
                inference_ms=0.0,
                active_tracks_count=0,
                latest_jpeg=None,
            )
        return run_id

    def process_frame(self, packet: FramePacket) -> FrameProcessResult:
        """Execute `detect -> track -> count -> write-on-crossing -> HUD/JPEG` for one frame."""
        if self._run_id is None:
            raise RuntimeError("Call start_run() or run_source() before process_frame().")

        t_frame_start = time.perf_counter()

        # 1. Optional low-light LAB-CLAHE pre-conditioning + Singleton FP32 detection + ROI filter
        t_det0 = time.perf_counter()
        det_input = (
            self.photometric.apply(packet.frame)
            if self.photometric is not None
            else packet.frame
        )
        with self._detector_lock:
            active_det = self.detector
        det_cfg = getattr(active_det, "config", None)
        base_conf = float(getattr(det_cfg, "conf_threshold", 0.25))
        low_thresh = float(getattr(self.tracker.config, "track_low_thresh", base_conf))
        raw_detections = invoke_detector(
            active_det,
            det_input,
            conf_threshold=min(base_conf, low_thresh),
        )
        if (
            self.roi_polygon_norm
            or self.min_box_area_px > 0.0
            or self.max_aspect_ratio > 0.0
        ):
            detections = filter_detections_by_roi_and_geometry(
                raw_detections,
                frame_size=(packet.width, packet.height),
                roi_polygon_norm=self.roi_polygon_norm,
                min_box_area_px=self.min_box_area_px,
                max_aspect_ratio=self.max_aspect_ratio,
            )
        else:
            detections = raw_detections
        inference_ms = (time.perf_counter() - t_det0) * 1000.0

        # 2. Multi-object tracking (ByteTrack two-stage association)
        active_tracks = self.tracker.update(
            detections,
            frame_index=packet.frame_index,
            video_time_s=packet.video_time_s,
        )
        active_by_id = {trk.tracker_track_id: trk for trk in active_tracks}
        expired_tracks = self.tracker.pop_closed_tracks()

        # 3. Directional virtual line counting O(T * L)
        with self._counter_lock:
            active_counter = self.counter
            crossing_events = active_counter.update(
                active_tracks,
                frame_index=packet.frame_index,
                video_time_s=packet.video_time_s,
                frame_size=(packet.width, packet.height),
            )

        # 4. Write-on-crossing / track-closure persistence (zero DB round-trips on quiet frames)
        expired_persisted = [
            t for t in expired_tracks if t.tracker_track_id in self._persisted_track_map
        ]
        if crossing_events or expired_persisted:
            with session_scope(self.session_factory) as session:
                repo = AnalyticsRepository(session)

                for ev in crossing_events:
                    event_ts = self._recorded_start_at + timedelta(
                        seconds=float(ev.video_time_s)
                    )
                    trk_obj = active_by_id.get(ev.tracker_track_id)

                    if (
                        ev.tracker_track_id not in self._persisted_track_map
                        and trk_obj is not None
                        and trk_obj.first_frame_idx < ev.frame_index
                    ):
                        first_ts = self._recorded_start_at + timedelta(
                            seconds=float(trk_obj.first_video_time_s)
                        )
                        repo.upsert_track(
                            pipeline_run_id=self._run_id,
                            tracker_track_id=ev.tracker_track_id,
                            class_id=ev.class_id,
                            seen_at=first_ts,
                            frame_index=trk_obj.first_frame_idx,
                        )

                    db_track = repo.upsert_track(
                        pipeline_run_id=self._run_id,
                        tracker_track_id=ev.tracker_track_id,
                        class_id=ev.class_id,
                        seen_at=event_ts,
                        frame_index=ev.frame_index,
                    )
                    self._persisted_track_map[ev.tracker_track_id] = int(db_track.track_id)

                    db_ev = repo.record_crossing_event(
                        track_id=int(db_track.track_id),
                        line_id=ev.line_id,
                        direction=ev.direction,
                        event_timestamp=event_ts,
                        frame_index=ev.frame_index,
                        video_time_s=float(ev.video_time_s),
                        confidence_score=float(ev.confidence),
                    )
                    self._recent_events.appendleft(
                        RecentCrossing(
                            event_id=int(db_ev.event_id) if db_ev is not None else None,
                            line_id=ev.line_id,
                            line_name=ev.line_name,
                            tracker_track_id=ev.tracker_track_id,
                            class_id=ev.class_id,
                            class_name=ev.class_name,
                            direction=ev.direction,
                            frame_index=ev.frame_index,
                            video_time_s=float(ev.video_time_s),
                            event_timestamp=event_ts,
                            confidence=float(ev.confidence),
                        )
                    )

                for closed_trk in expired_persisted:
                    db_track_id = self._persisted_track_map.pop(
                        closed_trk.tracker_track_id, None
                    )
                    if db_track_id is not None:
                        last_ts = self._recorded_start_at + timedelta(
                            seconds=float(closed_trk.last_video_time_s)
                        )
                        repo.close_track(
                            db_track_id,
                            final_class_id=closed_trk.class_id,
                            last_seen_at=last_ts,
                            last_frame_index=closed_trk.last_frame_idx,
                        )

        # 5. Measure end-to-end FPS & draw HUD + optional MJPEG buffer
        now_t = time.perf_counter()
        frame_dt = max(1e-6, now_t - (self._last_frame_wall_t or t_frame_start))
        self._last_frame_wall_t = now_t
        inst_fps = 1.0 / frame_dt
        self._ema_fps = inst_fps if self._ema_fps <= 0.0 else (0.8 * self._ema_fps + 0.2 * inst_fps)

        with self._counter_lock:
            hud_counter = self.counter
        annotated = draw_analytics_hud(
            packet.frame,
            tracks=active_tracks,
            counter=hud_counter,
            crossing_events=crossing_events,
            camera_name=self.camera_name,
            fps=self._ema_fps,
            inference_ms=inference_ms,
        )

        jpeg_bytes: bytes | None = None
        if self.encode_jpeg:
            ok, encoded = cv2.imencode(
                ".jpg",
                annotated,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if ok:
                jpeg_bytes = encoded.tobytes()

        active_track_dicts = tuple(
            {
                "tracker_track_id": int(t.tracker_track_id),
                "class_id": int(t.class_id),
                "class_name": str(t.class_name),
                "confidence": round(float(t.confidence), 3),
                "frames_seen": int(t.frames_seen),
                "centroid": [round(float(t.centroid[0]), 1), round(float(t.centroid[1]), 1)],
                "frame_index": int(packet.frame_index),
            }
            for t in active_tracks
        )

        self._frames_processed += 1
        with self._lock:
            prev_jpeg = self._snapshot.latest_jpeg
            self._snapshot = self._build_snapshot(
                status="running",
                frame_index=packet.frame_index,
                fps=self._ema_fps,
                inference_ms=inference_ms,
                active_tracks_count=len(active_tracks),
                latest_jpeg=jpeg_bytes if jpeg_bytes is not None else prev_jpeg,
                active_tracks=active_track_dicts,
            )

        return FrameProcessResult(
            frame_index=packet.frame_index,
            video_time_s=packet.video_time_s,
            detections=tuple(detections),
            active_tracks=tuple(active_tracks),
            crossing_events=tuple(crossing_events),
            annotated_frame=annotated,
            inference_ms=inference_ms,
            fps=self._ema_fps,
        )

    def finish_run(self, *, status: str = "completed") -> PipelineSnapshot:
        """Close remaining persisted tracks with majority-vote class_id and finalize `PipelineRun`."""
        if self._run_id is None:
            return self.get_snapshot()

        remaining = {
            trk.tracker_track_id: trk
            for trk in (*self.tracker.active_tracks(), *self.tracker.pop_closed_tracks())
        }

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            for tracker_tid, db_track_id in list(self._persisted_track_map.items()):
                trk_obj = remaining.get(tracker_tid)
                if trk_obj is not None:
                    last_ts = self._recorded_start_at + timedelta(
                        seconds=float(trk_obj.last_video_time_s)
                    )
                    repo.close_track(
                        db_track_id,
                        final_class_id=trk_obj.class_id,
                        last_seen_at=last_ts,
                        last_frame_index=trk_obj.last_frame_idx,
                    )
                else:
                    repo.close_track(db_track_id)
            self._persisted_track_map.clear()
            repo.finish_pipeline_run(
                self._run_id,
                status=status,
                metrics={
                    "frames_processed": int(self._frames_processed),
                    "avg_fps": round(float(self._ema_fps), 2),
                },
            )

        with self._lock:
            self._snapshot = self._build_snapshot(
                status=status,
                frame_index=self._snapshot.frame_index,
                fps=self._snapshot.fps,
                inference_ms=self._snapshot.inference_ms,
                active_tracks_count=0,
                latest_jpeg=self._snapshot.latest_jpeg,
            )
            return self._snapshot

    def run_source(
        self,
        source: Iterable[FramePacket],
        *,
        source_uri: str | Path,
        recorded_start_at: datetime | None = None,
        params: dict[str, Any] | None = None,
        on_frame: Callable[[FrameProcessResult], None] | None = None,
    ) -> PipelineSnapshot:
        """Process an entire `FramePacket` stream from start to finish with safe DB cleanup."""
        self.start_run(
            source_uri=source_uri,
            recorded_start_at=recorded_start_at,
            params=params,
        )
        terminal_status = "completed"
        try:
            for packet in source:
                if self._stop_event.is_set():
                    terminal_status = "stopped"
                    break
                result = self.process_frame(packet)
                if on_frame is not None:
                    on_frame(result)
                if self._stop_event.is_set():
                    terminal_status = "stopped"
                    break
        except Exception as exc:
            self._last_error = str(exc)
            self.finish_run(status="failed")
            raise

        return self.finish_run(status=terminal_status)

