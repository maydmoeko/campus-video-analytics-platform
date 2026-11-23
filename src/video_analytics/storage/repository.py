"""Repository layer for Seminar-2 operational persistence and 3NF dashboard queries.

Enforces repository-level invariants documented in ADR-0002:
  1. Cross-table model kind validation on pipeline_runs (detector vs. tracker).
  2. Soft-delete filtering via Camera.not_deleted() and CountingLine.deactivated_at IS NULL.
  3. Timezone-aware UTC enforcement across all timestamp inputs and outputs.
  4. Idempotent single-crossing protection per (track_id, line_id).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from video_analytics.storage.models import (
    AnnotationTask,
    Camera,
    CountingLine,
    Dataset,
    DetectionEvent,
    EvaluationRun,
    HardwareConfig,
    ModelVersion,
    ObjectClass,
    PipelineRun,
    Track,
    TrainingJob,
    VideoClip,
    VideoSession,
    utcnow,
)

DEFAULT_CLASS_ORDER: tuple[tuple[int, str], ...] = (
    (0, "person"),
    (1, "bicycle"),
    (2, "car"),
    (3, "motorcycle"),
    (4, "bus"),
    (5, "truck"),
)

_TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "stopped"})
_VALID_SPLIT_PURPOSES = frozenset({"train", "val", "test", "audit"})
_VALID_TASK_STATUSES = frozenset(
    {"pending_extract", "prelabeled", "in_cvat", "imported", "verified", "rejected"}
)
_VALID_TRAINING_SCALES = frozenset({"n", "s", "m"})
_VALID_TRAINING_STATUSES = frozenset(
    {"queued", "running", "completed", "failed", "cancelled"}
)
_VALID_EXPERIMENT_CODES = frozenset({"E1", "E2", "E3", "E4"})
_VALID_EVAL_SPLITS = frozenset({"val", "test", "clip"})
_HARDWARE_SPEC_FIELDS = (
    "gpu",
    "cpu",
    "ram_gb",
    "os",
    "cuda_version",
    "pytorch_version",
    "opencv_version",
)


def _ensure_utc(value: datetime, field_name: str) -> datetime:
    """Validate that a datetime is timezone-aware and normalize it to UTC."""
    if value.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware UTC, got naive datetime")
    return value.astimezone(timezone.utc)


class AnalyticsRepository:
    """Data-access facade over the Seminar-2 operational schema."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # Active camera & counting-line lookups (Soft-delete / deactivation safe)
    # ------------------------------------------------------------------
    def get_active_camera(self, camera_id: int) -> Camera | None:
        """Fetch a non-deleted camera by primary key."""
        stmt = select(Camera).where(
            Camera.camera_id == camera_id,
            Camera.not_deleted(),
        )
        return self.session.scalar(stmt)

    def get_active_camera_by_name(self, name: str) -> Camera | None:
        """Fetch a non-deleted camera by unique active name."""
        stmt = select(Camera).where(
            Camera.name == name,
            Camera.not_deleted(),
        )
        return self.session.scalar(stmt)

    def list_active_cameras(self, *, status: str | None = "active") -> list[Camera]:
        """List non-deleted cameras, optionally filtered by operational status."""
        stmt = select(Camera).where(Camera.not_deleted())
        if status is not None:
            stmt = stmt.where(Camera.status == status)
        stmt = stmt.order_by(Camera.camera_id.asc())
        return list(self.session.scalars(stmt).all())

    def list_active_counting_lines(self, camera_id: int) -> list[CountingLine]:
        """List active counting lines (deactivated_at IS NULL) for a non-deleted camera."""
        stmt = (
            select(CountingLine)
            .join(Camera, CountingLine.camera_id == Camera.camera_id)
            .where(
                CountingLine.camera_id == camera_id,
                Camera.not_deleted(),
                CountingLine.deactivated_at.is_(None),
            )
            .order_by(CountingLine.line_id.asc())
        )
        return list(self.session.scalars(stmt).all())

    # ------------------------------------------------------------------
    # Pipeline run lifecycle (enforces detector/tracker kind invariants)
    # ------------------------------------------------------------------
    def start_pipeline_run(
        self,
        *,
        camera_id: int,
        detector_model_id: int,
        tracker_model_id: int | None = None,
        source_uri: str,
        recorded_start_at: datetime,
        params: dict | None = None,
    ) -> PipelineRun:
        """Create a new PipelineRun after verifying camera and model kind invariants."""
        recorded_utc = _ensure_utc(recorded_start_at, "recorded_start_at")

        camera = self.get_active_camera(camera_id)
        if camera is None:
            raise ValueError(f"camera_id={camera_id} not found or deleted")

        detector = self.session.get(ModelVersion, detector_model_id)
        if detector is None or detector.kind != "detector":
            raise ValueError(
                f"detector_model_id={detector_model_id} must reference a "
                "model_versions row with kind='detector'"
            )

        if tracker_model_id is not None:
            tracker = self.session.get(ModelVersion, tracker_model_id)
            if tracker is None or tracker.kind != "tracker":
                raise ValueError(
                    f"tracker_model_id={tracker_model_id} must reference a "
                    "model_versions row with kind='tracker'"
                )

        run = PipelineRun(
            camera_id=camera_id,
            detector_model_id=detector_model_id,
            tracker_model_id=tracker_model_id,
            source_uri=source_uri,
            recorded_start_at=recorded_utc,
            params=params,
            status="running",
        )
        self.session.add(run)
        self.session.flush()
        return run

    def finish_pipeline_run(
        self,
        run_id: int,
        *,
        status: str = "completed",
        finished_at: datetime | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> PipelineRun:
        """Mark a PipelineRun as completed, failed, or stopped, optionally recording run metrics."""
        if status not in _TERMINAL_RUN_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(_TERMINAL_RUN_STATUSES)}, got {status!r}"
            )
        run = self.session.get(PipelineRun, run_id)
        if run is None:
            raise ValueError(f"run_id={run_id} not found")

        run.status = status
        run.finished_at = (
            _ensure_utc(finished_at, "finished_at")
            if finished_at is not None
            else utcnow()
        )
        if metrics:
            merged_params = dict(run.params) if isinstance(run.params, dict) else {}
            merged_params.update(metrics)
            run.params = merged_params
        self.session.flush()
        return run

    # ------------------------------------------------------------------
    # Track & crossing event write path
    # ------------------------------------------------------------------
    def upsert_track(
        self,
        *,
        pipeline_run_id: int,
        tracker_track_id: int,
        class_id: int,
        seen_at: datetime,
        frame_index: int,
    ) -> Track:
        """Create or update a ByteTrack trajectory within a pipeline run."""
        if frame_index < 0:
            raise ValueError(f"frame_index must be >= 0, got {frame_index}")
        seen_utc = _ensure_utc(seen_at, "seen_at")

        stmt = select(Track).where(
            Track.pipeline_run_id == pipeline_run_id,
            Track.tracker_track_id == tracker_track_id,
        )
        track = self.session.scalar(stmt)
        if track is None:
            track = Track(
                pipeline_run_id=pipeline_run_id,
                tracker_track_id=tracker_track_id,
                class_id=class_id,
                first_seen_at=seen_utc,
                last_seen_at=seen_utc,
                first_frame_index=frame_index,
                last_frame_index=frame_index,
                status="active",
            )
            self.session.add(track)
        else:
            track.class_id = class_id
            track.last_seen_at = seen_utc
            track.last_frame_index = frame_index

        self.session.flush()
        return track

    def close_track(
        self,
        track_id: int,
        *,
        final_class_id: int | None = None,
        last_seen_at: datetime | None = None,
        last_frame_index: int | None = None,
    ) -> Track:
        """Close an active track and finalize its majority-vote class_id (ADR-0002)."""
        track = self.session.get(Track, track_id)
        if track is None:
            raise ValueError(f"track_id={track_id} not found")

        if final_class_id is not None:
            track.class_id = final_class_id
        if last_seen_at is not None:
            track.last_seen_at = _ensure_utc(last_seen_at, "last_seen_at")
        if last_frame_index is not None:
            if last_frame_index < track.first_frame_index:
                raise ValueError("last_frame_index cannot precede first_frame_index")
            track.last_frame_index = last_frame_index

        track.status = "closed"
        self.session.flush()
        return track

    def record_crossing_event(
        self,
        *,
        track_id: int,
        line_id: int,
        direction: str,
        event_timestamp: datetime,
        frame_index: int,
        video_time_s: float,
        confidence_score: float | None = None,
        frame_ref: str | None = None,
    ) -> DetectionEvent | None:
        """Persist an IN/OUT crossing event at most once per (track_id, line_id).

        Returns the created DetectionEvent, or None if (track_id, line_id) was
        already counted (preventing boundary jitter from crashing the pipeline).
        """
        if direction not in ("IN", "OUT"):
            raise ValueError(f"direction must be 'IN' or 'OUT', got {direction!r}")
        if frame_index < 0:
            raise ValueError(f"frame_index must be >= 0, got {frame_index}")
        if video_time_s < 0.0:
            raise ValueError(f"video_time_s must be >= 0.0, got {video_time_s}")
        event_utc = _ensure_utc(event_timestamp, "event_timestamp")

        already_counted = self.session.scalar(
            select(DetectionEvent.event_id).where(
                DetectionEvent.track_id == track_id,
                DetectionEvent.line_id == line_id,
            )
        )
        if already_counted is not None:
            return None

        ev = DetectionEvent(
            track_id=track_id,
            line_id=line_id,
            direction=direction,
            event_timestamp=event_utc,
            frame_index=frame_index,
            video_time_s=video_time_s,
            confidence_score=confidence_score,
            frame_ref=frame_ref,
        )
        self.session.add(ev)
        self.session.flush()
        return ev

    # ------------------------------------------------------------------
    # 3NF Dashboard read & aggregation queries (events -> tracks -> runs -> cameras)
    # ------------------------------------------------------------------
    def _ordered_class_names(self) -> list[str]:
        rows = self.session.scalars(
            select(ObjectClass.class_name).order_by(ObjectClass.class_id.asc())
        ).all()
        return list(rows) if rows else [name for _, name in DEFAULT_CLASS_ORDER]

    def get_counts_by_class(
        self,
        *,
        camera_id: int | None = None,
        pipeline_run_id: int | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        include_deleted_cameras: bool = False,
    ) -> dict[str, dict[str, int]]:
        """Aggregate IN/OUT crossing counts per object class via 3NF joins."""
        summary: dict[str, dict[str, int]] = {
            cname: {"IN": 0, "OUT": 0} for cname in self._ordered_class_names()
        }

        stmt = (
            select(
                ObjectClass.class_name,
                DetectionEvent.direction,
                func.count(DetectionEvent.event_id),
            )
            .join(Track, DetectionEvent.track_id == Track.track_id)
            .join(ObjectClass, Track.class_id == ObjectClass.class_id)
            .join(PipelineRun, Track.pipeline_run_id == PipelineRun.run_id)
            .join(Camera, PipelineRun.camera_id == Camera.camera_id)
        )

        if not include_deleted_cameras:
            stmt = stmt.where(Camera.not_deleted())
        if camera_id is not None:
            stmt = stmt.where(PipelineRun.camera_id == camera_id)
        if pipeline_run_id is not None:
            stmt = stmt.where(Track.pipeline_run_id == pipeline_run_id)
        if start_time is not None:
            stmt = stmt.where(
                DetectionEvent.event_timestamp >= _ensure_utc(start_time, "start_time")
            )
        if end_time is not None:
            stmt = stmt.where(
                DetectionEvent.event_timestamp <= _ensure_utc(end_time, "end_time")
            )

        stmt = stmt.group_by(ObjectClass.class_name, DetectionEvent.direction)

        for class_name, direction, count_val in self.session.execute(stmt).all():
            summary.setdefault(class_name, {"IN": 0, "OUT": 0})[direction] = int(
                count_val
            )

        return summary

    def get_hourly_counts(
        self,
        *,
        camera_id: int | None = None,
        pipeline_run_id: int | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        include_deleted_cameras: bool = False,
    ) -> list[dict[str, object]]:
        """Aggregate IN/OUT crossings into sorted UTC hourly buckets for Chart.js."""
        bind = self.session.get_bind()
        is_pg = bind.dialect.name == "postgresql"

        if is_pg:
            hour_col = func.date_trunc("hour", DetectionEvent.event_timestamp)
            stmt = (
                select(
                    hour_col.label("hour_utc"),
                    DetectionEvent.direction,
                    func.count(DetectionEvent.event_id),
                )
                .join(Track, DetectionEvent.track_id == Track.track_id)
                .join(PipelineRun, Track.pipeline_run_id == PipelineRun.run_id)
                .join(Camera, PipelineRun.camera_id == Camera.camera_id)
            )
            if not include_deleted_cameras:
                stmt = stmt.where(Camera.not_deleted())
            if camera_id is not None:
                stmt = stmt.where(PipelineRun.camera_id == camera_id)
            if pipeline_run_id is not None:
                stmt = stmt.where(Track.pipeline_run_id == pipeline_run_id)
            if start_time is not None:
                stmt = stmt.where(
                    DetectionEvent.event_timestamp
                    >= _ensure_utc(start_time, "start_time")
                )
            if end_time is not None:
                stmt = stmt.where(
                    DetectionEvent.event_timestamp <= _ensure_utc(end_time, "end_time")
                )
            stmt = stmt.group_by(hour_col, DetectionEvent.direction).order_by(
                hour_col.asc()
            )

            buckets: dict[datetime, dict[str, int]] = defaultdict(
                lambda: {"IN": 0, "OUT": 0}
            )
            for raw_hour, direction, count_val in self.session.execute(stmt).all():
                hour_utc = _ensure_utc(raw_hour, "hour_utc").replace(
                    minute=0, second=0, microsecond=0
                )
                buckets[hour_utc][direction] = int(count_val)
        else:
            stmt = (
                select(DetectionEvent.event_timestamp, DetectionEvent.direction)
                .join(Track, DetectionEvent.track_id == Track.track_id)
                .join(PipelineRun, Track.pipeline_run_id == PipelineRun.run_id)
                .join(Camera, PipelineRun.camera_id == Camera.camera_id)
            )
            if not include_deleted_cameras:
                stmt = stmt.where(Camera.not_deleted())
            if camera_id is not None:
                stmt = stmt.where(PipelineRun.camera_id == camera_id)
            if pipeline_run_id is not None:
                stmt = stmt.where(Track.pipeline_run_id == pipeline_run_id)
            if start_time is not None:
                stmt = stmt.where(
                    DetectionEvent.event_timestamp
                    >= _ensure_utc(start_time, "start_time")
                )
            if end_time is not None:
                stmt = stmt.where(
                    DetectionEvent.event_timestamp <= _ensure_utc(end_time, "end_time")
                )
            stmt = stmt.order_by(DetectionEvent.event_timestamp.asc())

            buckets = defaultdict(lambda: {"IN": 0, "OUT": 0})
            for ev_ts, direction in self.session.execute(stmt).all():
                hour_utc = _ensure_utc(ev_ts, "event_timestamp").replace(
                    minute=0, second=0, microsecond=0
                )
                buckets[hour_utc][direction] += 1

        return [
            {"hour_utc": hr, "IN": counts["IN"], "OUT": counts["OUT"]}
            for hr, counts in sorted(buckets.items(), key=lambda item: item[0])
        ]

    def list_recent_events(
        self,
        *,
        limit: int = 50,
        camera_id: int | None = None,
        pipeline_run_id: int | None = None,
        include_deleted_cameras: bool = False,
    ) -> list[dict[str, object]]:
        """Return newest crossing events resolved with 3NF track, class, line, and camera metadata."""
        if limit <= 0:
            raise ValueError(f"limit must be > 0, got {limit}")

        stmt = (
            select(
                DetectionEvent.event_id,
                DetectionEvent.event_timestamp,
                DetectionEvent.direction,
                DetectionEvent.frame_index,
                DetectionEvent.video_time_s,
                DetectionEvent.confidence_score,
                Track.tracker_track_id,
                ObjectClass.class_name,
                CountingLine.name.label("line_name"),
                Camera.name.label("camera_name"),
            )
            .join(Track, DetectionEvent.track_id == Track.track_id)
            .join(ObjectClass, Track.class_id == ObjectClass.class_id)
            .join(CountingLine, DetectionEvent.line_id == CountingLine.line_id)
            .join(PipelineRun, Track.pipeline_run_id == PipelineRun.run_id)
            .join(Camera, PipelineRun.camera_id == Camera.camera_id)
        )

        if not include_deleted_cameras:
            stmt = stmt.where(Camera.not_deleted())
        if camera_id is not None:
            stmt = stmt.where(PipelineRun.camera_id == camera_id)
        if pipeline_run_id is not None:
            stmt = stmt.where(Track.pipeline_run_id == pipeline_run_id)

        stmt = stmt.order_by(
            DetectionEvent.event_timestamp.desc(),
            DetectionEvent.event_id.desc(),
        ).limit(limit)

        rows = self.session.execute(stmt).all()
        return [
            {
                "event_id": int(row.event_id),
                "event_timestamp": _ensure_utc(row.event_timestamp, "event_timestamp"),
                "direction": row.direction,
                "frame_index": int(row.frame_index),
                "video_time_s": float(row.video_time_s),
                "confidence_score": (
                    float(row.confidence_score)
                    if row.confidence_score is not None
                    else None
                ),
                "tracker_track_id": int(row.tracker_track_id),
                "class_name": row.class_name,
                "line_name": row.line_name,
                "camera_name": row.camera_name,
            }
            for row in rows
        ]

    def query_crossing_events(
        self,
        *,
        camera_id: int | None = None,
        pipeline_run_id: int | None = None,
        class_name: str | None = None,
        direction: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        q: str | None = None,
        page: int = 1,
        per_page: int = 25,
        include_deleted_cameras: bool = False,
    ) -> dict[str, object]:
        """Return parameterized, filtered, paginated 3NF crossing events with IN/OUT summary counts."""
        safe_page = max(1, int(page))
        safe_per = max(1, min(5000, int(per_page)))

        filters: list[object] = []
        if not include_deleted_cameras:
            filters.append(Camera.not_deleted())
        if camera_id is not None:
            filters.append(PipelineRun.camera_id == int(camera_id))
        if pipeline_run_id is not None:
            filters.append(Track.pipeline_run_id == int(pipeline_run_id))

        cls_clean = str(class_name or "").strip().lower()
        if cls_clean and cls_clean != "all":
            filters.append(func.lower(ObjectClass.class_name) == cls_clean)

        dir_clean = str(direction or "").strip().upper()
        if dir_clean in {"IN", "OUT"}:
            filters.append(DetectionEvent.direction == dir_clean)

        if start_time is not None:
            filters.append(
                DetectionEvent.event_timestamp >= _ensure_utc(start_time, "start_time")
            )
        if end_time is not None:
            filters.append(
                DetectionEvent.event_timestamp <= _ensure_utc(end_time, "end_time")
            )

        q_clean = str(q or "").strip()
        if q_clean:
            esc_q = (
                q_clean.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            like_pat = f"%{esc_q}%"
            q_preds: list[object] = [
                CountingLine.name.ilike(like_pat, escape="\\"),
                Camera.name.ilike(like_pat, escape="\\"),
                ObjectClass.class_name.ilike(like_pat, escape="\\"),
            ]
            num_token = q_clean.lstrip("#")
            if num_token.isdigit():
                tid_val = int(num_token)
                q_preds.append(Track.tracker_track_id == tid_val)
                q_preds.append(DetectionEvent.event_id == tid_val)
            filters.append(or_(*q_preds))

        def _apply_joins(stmt):
            return (
                stmt.join(Track, DetectionEvent.track_id == Track.track_id)
                .join(ObjectClass, Track.class_id == ObjectClass.class_id)
                .join(CountingLine, DetectionEvent.line_id == CountingLine.line_id)
                .join(PipelineRun, Track.pipeline_run_id == PipelineRun.run_id)
                .join(Camera, PipelineRun.camera_id == Camera.camera_id)
            )

        # 1. Single indexed grouped aggregate for IN / OUT / total
        cnt_stmt = _apply_joins(
            select(DetectionEvent.direction, func.count(DetectionEvent.event_id))
        )
        for cond in filters:
            cnt_stmt = cnt_stmt.where(cond)
        cnt_stmt = cnt_stmt.group_by(DetectionEvent.direction)

        in_count = 0
        out_count = 0
        for d_val, c_val in self.session.execute(cnt_stmt).all():
            if d_val == "IN":
                in_count = int(c_val)
            elif d_val == "OUT":
                out_count = int(c_val)
        total = in_count + out_count
        total_pages = max(1, (total + safe_per - 1) // safe_per)
        if safe_page > total_pages:
            safe_page = total_pages

        # 2. Paginated rows ordered reverse-chronologically via event_timestamp index
        row_stmt = _apply_joins(
            select(
                DetectionEvent.event_id,
                DetectionEvent.event_timestamp,
                DetectionEvent.direction,
                DetectionEvent.frame_index,
                DetectionEvent.video_time_s,
                DetectionEvent.confidence_score,
                Track.tracker_track_id,
                ObjectClass.class_name,
                CountingLine.name.label("line_name"),
                Camera.name.label("camera_name"),
            )
        )
        for cond in filters:
            row_stmt = row_stmt.where(cond)
        row_stmt = (
            row_stmt.order_by(
                DetectionEvent.event_timestamp.desc(),
                DetectionEvent.event_id.desc(),
            )
            .offset((safe_page - 1) * safe_per)
            .limit(safe_per)
        )

        rows = self.session.execute(row_stmt).all()
        events = [
            {
                "event_id": int(row.event_id),
                "event_timestamp": _ensure_utc(row.event_timestamp, "event_timestamp"),
                "direction": row.direction,
                "frame_index": int(row.frame_index),
                "video_time_s": float(row.video_time_s),
                "confidence_score": (
                    float(row.confidence_score)
                    if row.confidence_score is not None
                    else None
                ),
                "tracker_track_id": int(row.tracker_track_id),
                "class_name": row.class_name,
                "line_name": row.line_name,
                "camera_name": row.camera_name,
            }
            for row in rows
        ]
        return {
            "events": events,
            "total": total,
            "in_count": in_count,
            "out_count": out_count,
            "page": safe_page,
            "per_page": safe_per,
            "total_pages": total_pages,
        }

    # ------------------------------------------------------------------
    # Domain 2: Video Sessions, Clips, Datasets & Annotation Tasks
    # ------------------------------------------------------------------
    def _require_active_session(self, session_id: int) -> VideoSession:
        vs = self.session.scalar(
            select(VideoSession).where(
                VideoSession.session_id == session_id,
                VideoSession.not_deleted(),
            )
        )
        if vs is None:
            raise ValueError(f"session_id={session_id} not found or deleted")
        return vs

    def _require_detector_model(self, model_id: int, field_name: str) -> ModelVersion:
        model = self.session.get(ModelVersion, model_id)
        if model is None or model.kind != "detector":
            raise ValueError(
                f"{field_name}={model_id} must reference a detector ModelVersion"
            )
        return model

    def register_video_session(
        self,
        *,
        session_code: str,
        source_dir: str,
        start_time: datetime,
        end_time: datetime | None = None,
        camera_id: int | None = None,
        fps: float | None = None,
        resolution_width: int | None = None,
        resolution_height: int | None = None,
        weather_conditions: str | None = None,
        time_block: str | None = None,
        condition_tag: str | None = None,
        video_codec: str | None = None,
        notes: str | None = None,
    ) -> VideoSession:
        """Create a Domain 2 VideoSession with normalized UTC bounds."""
        if camera_id is not None and self.get_active_camera(camera_id) is None:
            raise ValueError(f"camera_id={camera_id} not found or deleted")

        vs = VideoSession(
            camera_id=camera_id,
            session_code=session_code,
            source_dir=source_dir,
            start_time=_ensure_utc(start_time, "start_time"),
            end_time=(
                _ensure_utc(end_time, "end_time") if end_time is not None else None
            ),
            fps=fps,
            resolution_width=resolution_width,
            resolution_height=resolution_height,
            weather_conditions=weather_conditions,
            time_block=time_block,
            condition_tag=condition_tag,
            video_codec=video_codec,
            notes=notes,
        )
        self.session.add(vs)
        self.session.flush()
        return vs

    def register_video_clip(
        self,
        *,
        session_id: int,
        file_path: str,
        sha256: str,
        fps: float,
        duration_s: float,
        width: int,
        height: int,
        frame_count: int,
    ) -> VideoClip:
        """Register an immutable recorded VideoClip belonging to a VideoSession."""
        self._require_active_session(session_id)
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if duration_s < 0:
            raise ValueError(f"duration_s must be >= 0, got {duration_s}")
        if width <= 0 or height <= 0:
            raise ValueError(f"resolution must be positive, got {width}x{height}")
        if frame_count < 0:
            raise ValueError(f"frame_count must be >= 0, got {frame_count}")

        clip = VideoClip(
            session_id=session_id,
            file_path=file_path,
            sha256=sha256,
            fps=float(fps),
            duration_s=float(duration_s),
            width=int(width),
            height=int(height),
            frame_count=int(frame_count),
        )
        self.session.add(clip)
        self.session.flush()
        return clip

    def create_dataset(
        self,
        *,
        name: str,
        version: str,
        data_yaml_path: str,
        created_by: int | None = None,
        parent_dataset_id: int | None = None,
        split_seed: int | None = None,
        notes: str | None = None,
    ) -> Dataset:
        """Create a mutable draft Dataset record prior to anti-leakage freeze."""
        ds = Dataset(
            name=name,
            version=version,
            data_yaml_path=data_yaml_path,
            created_by=created_by,
            parent_dataset_id=parent_dataset_id,
            split_seed=split_seed,
            notes=notes,
            status="draft",
        )
        self.session.add(ds)
        self.session.flush()
        return ds

    def freeze_dataset(
        self,
        dataset_id: int,
        *,
        manifest_sha256: str,
        frozen_at: datetime | None = None,
    ) -> Dataset:
        """Transition a Dataset to immutable frozen status with manifest SHA-256."""
        if not manifest_sha256:
            raise ValueError("manifest_sha256 is required to freeze a dataset")
        ds = self.session.scalar(
            select(Dataset).where(
                Dataset.dataset_id == dataset_id, Dataset.not_deleted()
            )
        )
        if ds is None:
            raise ValueError(f"dataset_id={dataset_id} not found or deleted")
        if ds.status == "frozen" and ds.manifest_sha256 != manifest_sha256:
            raise ValueError(
                f"dataset_id={dataset_id} is already frozen with a different manifest"
            )
        ds.status = "frozen"
        ds.manifest_sha256 = manifest_sha256
        ds.frozen_at = (
            _ensure_utc(frozen_at, "frozen_at") if frozen_at is not None else utcnow()
        )
        self.session.flush()
        return ds

    def create_annotation_task(
        self,
        *,
        session_id: int,
        clip_id: int,
        split_purpose: str,
        dataset_id: int | None = None,
        cvat_task_id: int | None = None,
        cvat_project_name: str | None = None,
        prelabel_model_id: int | None = None,
        prelabel_used_sahi: bool = False,
        prelabel_snapshot_dir: str | None = None,
        status: str | None = None,
    ) -> AnnotationTask:
        """Register a CVAT annotation task while enforcing zero pre-labeling on `test`."""
        if split_purpose not in _VALID_SPLIT_PURPOSES:
            raise ValueError(
                f"split_purpose must be one of {sorted(_VALID_SPLIT_PURPOSES)}"
            )
        if split_purpose == "test" and (
            prelabel_model_id is not None or prelabel_used_sahi
        ):
            raise ValueError(
                "split_purpose='test' must remain uncontaminated (no prelabel_model_id or SAHI)"
            )
        self._require_active_session(session_id)
        clip = self.session.get(VideoClip, clip_id)
        if clip is None:
            raise ValueError(f"clip_id={clip_id} not found")
        if prelabel_model_id is not None:
            self._require_detector_model(prelabel_model_id, "prelabel_model_id")

        effective_status = status or (
            "prelabeled" if prelabel_model_id is not None else "pending_extract"
        )
        if effective_status not in _VALID_TASK_STATUSES:
            raise ValueError(f"Invalid annotation task status {effective_status!r}")

        task = AnnotationTask(
            session_id=session_id,
            clip_id=clip_id,
            dataset_id=dataset_id,
            split_purpose=split_purpose,
            status=effective_status,
            cvat_task_id=cvat_task_id,
            cvat_project_name=cvat_project_name,
            prelabel_model_id=prelabel_model_id,
            prelabel_used_sahi=bool(prelabel_used_sahi),
            prelabel_snapshot_dir=prelabel_snapshot_dir,
        )
        self.session.add(task)
        self.session.flush()
        return task

    def update_annotation_task_qa(
        self,
        task_id: int,
        *,
        status: str | None = None,
        cvat_task_id: int | None = None,
        cvat_export_zip_path: str | None = None,
        frame_count: int | None = None,
        labeled_frames: int | None = None,
        box_count: int | None = None,
        precision_prelabel: float | None = None,
        recall_prelabel: float | None = None,
        edit_rate_union: float | None = None,
        fn_added_rate: float | None = None,
        fp_deleted_rate: float | None = None,
        iaa_f1_50: float | None = None,
        iaa_cohen_kappa: float | None = None,
    ) -> AnnotationTask:
        """Persist imported CVAT counts, pre-label edit rates, and IAA telemetry."""
        task = self.session.get(AnnotationTask, task_id)
        if task is None:
            raise ValueError(f"task_id={task_id} not found")
        if status is not None:
            if status not in _VALID_TASK_STATUSES:
                raise ValueError(f"Invalid annotation task status {status!r}")
            task.status = status

        updates = {
            "cvat_task_id": cvat_task_id,
            "cvat_export_zip_path": cvat_export_zip_path,
            "frame_count": frame_count,
            "labeled_frames": labeled_frames,
            "box_count": box_count,
            "precision_prelabel": precision_prelabel,
            "recall_prelabel": recall_prelabel,
            "edit_rate_union": edit_rate_union,
            "fn_added_rate": fn_added_rate,
            "fp_deleted_rate": fp_deleted_rate,
            "iaa_f1_50": iaa_f1_50,
            "iaa_cohen_kappa": iaa_cohen_kappa,
        }
        for field, value in updates.items():
            if value is not None:
                setattr(task, field, value)
        self.session.flush()
        return task

    # ------------------------------------------------------------------
    # Domain 3: Training Jobs, Hardware Configs & Experiment Benchmarks
    # ------------------------------------------------------------------
    def _ensure_no_active_training_job(self, *, exclude_job_id: int | None = None) -> None:
        stmt = select(TrainingJob.job_id).where(TrainingJob.status == "running")
        if exclude_job_id is not None:
            stmt = stmt.where(TrainingJob.job_id != exclude_job_id)
        active_id = self.session.scalar(stmt)
        if active_id is not None:
            raise ValueError(
                f"Training job {active_id} is already running; single-GPU GTX 1080 allows only one active job"
            )

    def create_training_job(
        self,
        *,
        dataset_id: int,
        scale: str,
        epochs: int,
        imgsz: int,
        batch: int,
        seed: int,
        run_dir: str,
        git_commit: str,
        config_hash: str,
        base_model_id: int | None = None,
        created_by: int | None = None,
        rect: bool = True,
        amp: bool = False,
        half: bool = False,
        status: str = "queued",
        pid: int | None = None,
    ) -> TrainingJob:
        """Queue or start a strictly FP32 Ultralytics training job."""
        if scale not in _VALID_TRAINING_SCALES:
            raise ValueError(f"scale must be one of {sorted(_VALID_TRAINING_SCALES)}")
        if epochs <= 0 or imgsz < 320 or batch <= 0:
            raise ValueError("Training requires epochs > 0, imgsz >= 320, batch > 0")
        if amp or half:
            raise ValueError("GTX 1080 Pascal requires FP32 (amp=False, half=False)")
        if status not in _VALID_TRAINING_STATUSES:
            raise ValueError(f"Invalid training job status {status!r}")
        ds = self.session.get(Dataset, dataset_id)
        if ds is None or ds.deleted_at is not None:
            raise ValueError(f"dataset_id={dataset_id} not found")
        if ds.status != "frozen":
            raise ValueError(
                f"dataset_id={dataset_id} must have status='frozen' before training, got {ds.status!r}"
            )
        if base_model_id is not None:
            self._require_detector_model(base_model_id, "base_model_id")
        if status == "running":
            self._ensure_no_active_training_job()

        job = TrainingJob(
            dataset_id=dataset_id,
            base_model_id=base_model_id,
            created_by=created_by,
            scale=scale,
            epochs=int(epochs),
            imgsz=int(imgsz),
            batch=int(batch),
            seed=int(seed),
            rect=bool(rect),
            amp=False,
            half=False,
            status=status,
            pid=pid,
            run_dir=run_dir,
            git_commit=git_commit,
            config_hash=config_hash,
            started_at=utcnow() if status == "running" else None,
        )
        self.session.add(job)
        self.session.flush()
        return job

    def transition_training_job(
        self,
        job_id: int,
        *,
        status: str,
        pid: int | None = None,
        results_csv_path: str | None = None,
        error_message: str | None = None,
    ) -> TrainingJob:
        """Transition a TrainingJob status while preserving single-active GPU locking."""
        if status not in _VALID_TRAINING_STATUSES:
            raise ValueError(f"Invalid training job status {status!r}")
        job = self.session.get(TrainingJob, job_id)
        if job is None:
            raise ValueError(f"job_id={job_id} not found")
        if status == "running":
            self._ensure_no_active_training_job(exclude_job_id=job_id)
            if job.started_at is None:
                job.started_at = utcnow()
        elif status in {"completed", "failed", "cancelled"}:
            job.finished_at = utcnow()

        job.status = status
        if pid is not None:
            job.pid = pid
        if results_csv_path is not None:
            job.results_csv_path = results_csv_path
        if error_message is not None:
            job.error_message = error_message
        self.session.flush()
        return job

    def get_or_create_hardware_config(
        self,
        *,
        gpu: str | None = None,
        cpu: str | None = None,
        ram_gb: int | None = None,
        os: str | None = None,
        cuda_version: str | None = None,
        pytorch_version: str | None = None,
        opencv_version: str | None = None,
    ) -> HardwareConfig:
        """Return existing HardwareConfig matching all fingerprint fields or create one."""
        spec = {
            "gpu": gpu,
            "cpu": cpu,
            "ram_gb": ram_gb,
            "os": os,
            "cuda_version": cuda_version,
            "pytorch_version": pytorch_version,
            "opencv_version": opencv_version,
        }
        stmt = select(HardwareConfig)
        for field in _HARDWARE_SPEC_FIELDS:
            col = getattr(HardwareConfig, field)
            val = spec[field]
            stmt = stmt.where(col.is_(None) if val is None else (col == val))

        existing = self.session.scalar(stmt)
        if existing is not None:
            return existing

        hw = HardwareConfig(**spec)
        self.session.add(hw)
        self.session.flush()
        return hw

    def record_evaluation_run(
        self,
        *,
        experiment_code: str,
        detector_model_id: int,
        dataset_id: int | None = None,
        session_id: int | None = None,
        clip_id: int | None = None,
        training_job_id: int | None = None,
        split_name: str | None = None,
        clip_ref: str | None = None,
        tracker_model_id: int | None = None,
        config_id: int | None = None,
        executed_by: int | None = None,
        precision: float | None = None,
        recall: float | None = None,
        f1_score: float | None = None,
        map_50: float | None = None,
        map_50_95: float | None = None,
        mota: float | None = None,
        idf1: float | None = None,
        id_switches: int | None = None,
        gt_tracks: int | None = None,
        id_switch_rate: float | None = None,
        avg_fps: float | None = None,
        latency_ms: float | None = None,
        latency_p50_ms: float | None = None,
        latency_p95_ms: float | None = None,
        latency_p99_ms: float | None = None,
        eval_params_json: dict | None = None,
        size_bucket_metrics_json: dict | None = None,
        per_condition_metrics_json: dict | None = None,
        confusion_matrix_json: dict | list | None = None,
        config_hash: str | None = None,
    ) -> EvaluationRun:
        """Persist an append-only E1..E4 evaluation benchmark record."""
        if experiment_code not in _VALID_EXPERIMENT_CODES:
            raise ValueError(
                f"experiment_code must be one of {sorted(_VALID_EXPERIMENT_CODES)}"
            )
        if split_name is not None and split_name not in _VALID_EVAL_SPLITS:
            raise ValueError(
                f"split_name must be one of {sorted(_VALID_EVAL_SPLITS)}"
            )
        if dataset_id is None and clip_ref is None and clip_id is None:
            raise ValueError("EvaluationRun requires dataset_id, clip_ref, or clip_id")
        self._require_detector_model(detector_model_id, "detector_model_id")

        ev = EvaluationRun(
            experiment_code=experiment_code,
            dataset_id=dataset_id,
            session_id=session_id,
            clip_id=clip_id,
            training_job_id=training_job_id,
            split_name=split_name,
            clip_ref=clip_ref,
            detector_model_id=detector_model_id,
            tracker_model_id=tracker_model_id,
            config_id=config_id,
            executed_by=executed_by,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            map_50=map_50,
            map_50_95=map_50_95,
            mota=mota,
            idf1=idf1,
            id_switches=id_switches,
            gt_tracks=gt_tracks,
            id_switch_rate=id_switch_rate,
            avg_fps=avg_fps,
            latency_ms=latency_ms,
            latency_p50_ms=latency_p50_ms,
            latency_p95_ms=latency_p95_ms,
            latency_p99_ms=latency_p99_ms,
            eval_params_json=eval_params_json,
            size_bucket_metrics_json=size_bucket_metrics_json,
            per_condition_metrics_json=per_condition_metrics_json,
            confusion_matrix_json=confusion_matrix_json,
            config_hash=config_hash,
        )
        self.session.add(ev)
        self.session.flush()
        return ev

    def list_experiment_runs(
        self,
        *,
        experiment_code: str | None = None,
        dataset_id: int | None = None,
    ) -> list[EvaluationRun]:
        """List stored EvaluationRun benchmarks sorted newest-first."""
        stmt = select(EvaluationRun)
        if experiment_code is not None:
            stmt = stmt.where(EvaluationRun.experiment_code == experiment_code)
        if dataset_id is not None:
            stmt = stmt.where(EvaluationRun.dataset_id == dataset_id)
        stmt = stmt.order_by(EvaluationRun.run_at.desc(), EvaluationRun.run_id.desc())
        return list(self.session.scalars(stmt).all())

