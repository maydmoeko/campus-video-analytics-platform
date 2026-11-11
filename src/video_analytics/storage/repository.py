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

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from video_analytics.storage.models import (
    Camera,
    CountingLine,
    DetectionEvent,
    ModelVersion,
    ObjectClass,
    PipelineRun,
    Track,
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
    ) -> PipelineRun:
        """Mark a PipelineRun as completed, failed, or stopped."""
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

