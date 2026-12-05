"""Live pipeline stream worker, MJPEG generator, stats, and counting-line service."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
import threading
import time
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session

from video_analytics.capture.timestamps import parse_recorded_timestamp
from video_analytics.capture.video_source import (
    LatestFrameVideoSource,
    OpenCVVideoSource,
    parse_capture_target,
)
from video_analytics.common.config import ConfigValidationError, CountingLineSpec
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.common.logging import get_logger
from video_analytics.counting.virtual_line import VirtualLineCounter
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.dashboard.services.training_service import TrainingService
from video_analytics.pipeline.orchestrator import counting_line_row_to_spec
from video_analytics.storage.repositories import AnalyticsRepository

logger = get_logger("dashboard.services.pipeline")


class PipelineControlService:
    """Typed service managing live capture, MJPEG feed, stats, and gate counting lines."""

    def __init__(self, ctx: ServiceContext, training: TrainingService) -> None:
        self.ctx = ctx
        self.training = training
        self._stream_thread: threading.Thread | None = None
        self._standby_cache: dict[tuple[str, str, str], bytes] = {}

    def build_standby_jpeg(self, camera_name: str, status: str) -> bytes:
        """Render and cache a clean 1280x720 standby frame with dynamic host precision badge."""
        badge = detect_host_hardware().precision_badge
        key = (camera_name, status, badge)
        cached = self._standby_cache.get(key)
        if cached is not None:
            return cached

        canvas = np.full((720, 1280, 3), (24, 28, 36), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (1280, 48), (15, 18, 25), -1)
        cv2.putText(
            canvas,
            f"CAM: {camera_name}  |  STATUS: {status.upper()}  |  YOLOv8 {badge} + ByteTrack",
            (20, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 238, 248),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Campus Video Analytics Stream Ready",
            (355, 345),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (130, 200, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Start a recorded clip, webcam, or RTSP feed from the Operator panel",
            (315, 392),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (175, 185, 200),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("Failed to encode standby JPEG frame.")
        data = buf.tobytes()
        self._standby_cache[key] = data
        return data

    def iter_mjpeg_frames(
        self,
        *,
        single_frame: bool = False,
        fps_cap: float = 20.0,
    ) -> Iterator[bytes]:
        """Yield `multipart/x-mixed-replace` JPEG frames, throttling unchanged idle standby frames."""
        active_interval = 1.0 / max(1.0, fps_cap)
        last_sig: tuple[str, int, Any] | None = None
        while True:
            snap = self.ctx.orchestrator.get_snapshot()
            sig = (snap.status, snap.frame_index, snap.updated_at)
            jpeg = snap.latest_jpeg or self.build_standby_jpeg(
                snap.camera_name, snap.status
            )
            header = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
            )
            yield header + jpeg + b"\r\n"
            if single_frame:
                break
            if snap.status == "running" or sig != last_sig:
                last_sig = sig
                time.sleep(active_interval)
            else:
                for _ in range(10):
                    time.sleep(0.1)
                    nxt = self.ctx.orchestrator.get_snapshot()
                    if (nxt.status, nxt.frame_index, nxt.updated_at) != sig:
                        break

    def build_stats_payload(
        self,
        *,
        camera_id: int | None = None,
        include_hourly: bool = True,
        include_recent: bool = True,
    ) -> dict[str, Any]:
        """Combine live snapshot with 3NF DB aggregates for `/api/stats`."""
        snap = self.ctx.orchestrator.get_snapshot()
        target_cam = camera_id if camera_id is not None else snap.camera_id

        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            db_counts = repo.get_counts_by_class(camera_id=target_cam)
            hourly = (
                repo.get_hourly_counts(camera_id=target_cam) if include_hourly else []
            )
            recent_db = (
                repo.list_recent_events(limit=15, camera_id=target_cam)
                if include_recent
                else []
            )

        total_in = sum(v["IN"] for v in db_counts.values())
        total_out = sum(v["OUT"] for v in db_counts.values())
        active_inside = max(0, total_in - total_out)

        return {
            "run_id": snap.run_id,
            "camera_id": target_cam,
            "camera_name": snap.camera_name,
            "status": snap.status,
            "source_uri": snap.source_uri,
            "frame_index": snap.frame_index,
            "fps": round(snap.fps, 2),
            "inference_ms": round(snap.inference_ms, 2),
            "active_tracks_count": snap.active_tracks_count,
            "total_in": total_in,
            "total_out": total_out,
            "active_inside": active_inside,
            "counts_by_class": db_counts,
            "hourly_counts": [
                {
                    "hour_utc": item["hour_utc"].isoformat(),
                    "IN": item["IN"],
                    "OUT": item["OUT"],
                }
                for item in hourly
            ],
            "recent_events": [
                {
                    "event_id": ev["event_id"],
                    "event_timestamp": ev["event_timestamp"].isoformat(),
                    "camera_name": ev["camera_name"],
                    "line_name": ev["line_name"],
                    "class_name": ev["class_name"],
                    "direction": ev["direction"],
                    "tracker_track_id": ev["tracker_track_id"],
                    "confidence_score": ev["confidence_score"],
                }
                for ev in recent_db
            ],
            "training": self.training.get_training_state(),
            "updated_at": snap.updated_at.isoformat(),
        }

    def start_video_stream(
        self,
        *,
        video_source: str,
        max_frames: int | None = None,
    ) -> dict[str, Any]:
        """Launch background `OpenCVVideoSource -> PipelineOrchestrator` thread."""
        target = parse_capture_target(
            video_source,
            repo_root=self.ctx.repo_root,
            allow_loopback_http=self.ctx.allow_loopback_http,
        )

        self.stop_video_stream()
        rec_utc = parse_recorded_timestamp(target.source_uri)

        def _worker() -> None:
            try:
                if self.ctx.capture_source_factory is not None and target.is_live:
                    ctx_src = self.ctx.capture_source_factory(target.source_uri)
                    use_latest = False
                else:
                    base_src = OpenCVVideoSource(
                        target.open_arg,
                        fallback_fps=self.ctx.lifecycle_config.fps_profile.native_fps,
                        max_frames=max_frames,
                        allow_loopback_http=self.ctx.allow_loopback_http,
                        repo_root=self.ctx.repo_root if target.kind != "file" else None,
                    )
                    use_latest = (
                        target.is_live
                        and self.ctx.lifecycle_config.fps_profile.drop_frames_when_behind
                    )
                    ctx_src = LatestFrameVideoSource(base_src) if use_latest else base_src
                with ctx_src as src:
                    self.ctx.orchestrator.run_source(
                        src,
                        source_uri=target.source_uri,
                        recorded_start_at=rec_utc,
                        params={
                            "half": False,
                            "source_kind": target.kind,
                            "native_fps": self.ctx.lifecycle_config.fps_profile.native_fps,
                            "drop_frames_when_behind": use_latest,
                        },
                    )
            except Exception as exc:
                logger.error("Background video stream failed: %s", exc)

        t = threading.Thread(target=_worker, name="cva-stream-worker", daemon=True)
        self._stream_thread = t
        t.start()
        return {
            "status": "started",
            "source_uri": target.source_uri,
            "source_kind": target.kind,
        }

    def stop_video_stream(self) -> dict[str, Any]:
        """Signal the active video worker thread (if any) to stop cleanly."""
        self.ctx.orchestrator.request_stop()
        t = self._stream_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        return {"status": "stopped"}

    def _apply_counting_line_updates(
        self,
        session: Session,
        *,
        line_coords: Any = None,
        in_dir: Any = None,
    ) -> list[CountingLineSpec]:
        if line_coords is None and in_dir is None:
            return []
        repo = AnalyticsRepository(session)
        lines = repo.list_active_counting_lines(self.ctx.orchestrator.camera_id)
        if not lines:
            return []
        primary = lines[0]
        if line_coords is not None:
            if not isinstance(line_coords, list) or len(line_coords) != 2:
                raise ConfigValidationError(
                    "line_coordinates must contain exactly 2 points."
                )
            primary.coordinates = [
                {"x": int(line_coords[0]["x"]), "y": int(line_coords[0]["y"])},
                {"x": int(line_coords[1]["x"]), "y": int(line_coords[1]["y"])},
            ]
        if in_dir is not None:
            if in_dir not in {"positive", "negative"}:
                raise ConfigValidationError(
                    "in_direction must be 'positive' or 'negative'."
                )
            primary.in_direction = str(in_dir)
        session.flush()
        return [counting_line_row_to_spec(r) for r in lines]

    def update_counting_lines(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Operator/Admin endpoint updating active virtual gate line coords and IN direction."""
        line_coords = payload.get("line_coordinates")
        in_dir = payload.get("in_direction")
        if (
            line_coords is None
            and in_dir is None
            and isinstance(payload.get("lines"), list)
            and payload["lines"]
        ):
            first_line = payload["lines"][0]
            if isinstance(first_line, dict):
                line_coords = first_line.get("coordinates") or first_line.get(
                    "line_coordinates"
                )
                in_dir = first_line.get("in_direction")
        if line_coords is None and in_dir is None:
            raise ConfigValidationError("Provide line_coordinates or in_direction.")
        with self.ctx.db_scope() as session:
            updated_specs = self._apply_counting_line_updates(
                session, line_coords=line_coords, in_dir=in_dir
            )
        if updated_specs:
            self.ctx.orchestrator.counter = VirtualLineCounter(
                updated_specs,
                min_track_frames=getattr(
                    self.ctx.orchestrator.counter, "min_track_frames", 2
                ),
            )
        return {"status": "updated", "lines": len(updated_specs)}

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist detector thresholds (`FP32` `half=False`) and optional line coords."""
        if "half" in payload and payload["half"] is not False:
            raise ConfigValidationError(
                "GTX 1080 Pascal GP104 requires FP32 inference (half must be False)."
            )

        conf = float(payload.get("conf_threshold", 0.25))
        iou = float(payload.get("iou_threshold", 0.45))
        if not (0.05 <= conf <= 0.99):
            raise ConfigValidationError(
                "conf_threshold must be between 0.05 and 0.99."
            )
        if not (0.05 <= iou <= 0.99):
            raise ConfigValidationError("iou_threshold must be between 0.05 and 0.99.")

        line_coords = payload.get("line_coordinates")
        in_dir = payload.get("in_direction")

        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            repo.update_model_config(
                self.ctx.orchestrator.detector_model_id,
                {
                    "conf_threshold": conf,
                    "iou_threshold": iou,
                    "half": False,
                },
            )

            updated_specs = self._apply_counting_line_updates(
                session, line_coords=line_coords, in_dir=in_dir
            )

        det_cfg = getattr(self.ctx.orchestrator.detector, "config", None)
        if det_cfg is not None and hasattr(self.ctx.orchestrator.detector, "config"):
            self.ctx.orchestrator.detector.config = replace(  # type: ignore[attr-defined]
                det_cfg,
                conf_threshold=conf,
                iou_threshold=iou,
                half=False,
            )
        if updated_specs:
            self.ctx.orchestrator.counter = VirtualLineCounter(
                updated_specs,
                min_track_frames=getattr(
                    self.ctx.orchestrator.counter, "min_track_frames", 2
                ),
            )

        return {
            "status": "updated",
            "conf_threshold": conf,
            "iou_threshold": iou,
            "half": False,
        }

    def list_pipeline_runs(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """List recent `PipelineRun` records joined with `Camera.name` in a single SQL query."""
        with self.ctx.db_scope() as session:
            rows_raw = AnalyticsRepository(session).list_pipeline_runs_with_camera(
                limit=limit
            )

        rows: list[dict[str, Any]] = []
        for r, cam_name in rows_raw:
            params = r.params if isinstance(r.params, dict) else {}
            raw_frames = params.get("frames_processed")
            frames_processed = (
                int(raw_frames) if isinstance(raw_frames, (int, float)) else None
            )
            raw_fps = params.get("avg_fps")
            avg_fps = float(raw_fps) if isinstance(raw_fps, (int, float)) else None
            finished_iso = r.finished_at.isoformat() if r.finished_at else None
            rows.append(
                {
                    "run_id": int(r.run_id),
                    "camera_id": int(r.camera_id),
                    "camera_name": cam_name or f"cam#{r.camera_id}",
                    "source_uri": r.source_uri,
                    "status": r.status,
                    "frames_processed": frames_processed,
                    "avg_fps": avg_fps,
                    "started_at": r.started_at.isoformat() if r.started_at else None,
                    "finished_at": finished_iso,
                    "ended_at": finished_iso,
                }
            )
        return rows


PipelineServiceMixin = PipelineControlService
