"""Domain 1 Operations repository: cameras, models, lines, runs, tracks & 3NF events (`[REQ-011-02]`)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, or_, select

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
from video_analytics.storage.repositories.base import (
    DEFAULT_CLASS_ORDER,
    BaseRepository,
    _TERMINAL_RUN_STATUSES,
    _ensure_utc,
)


class OperationsRepository(BaseRepository):
    """Data-access methods for Domain 1 operational tables (`ADR-0002` invariants enforced)."""

    # ------------------------------------------------------------------
    # Cameras & counting lines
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

    def get_first_active_camera(self) -> Camera | None:
        """Fetch the lowest-ID non-deleted camera."""
        return self.session.scalar(
            select(Camera).where(Camera.not_deleted()).order_by(Camera.camera_id.asc())
        )

    def list_active_cameras(self, *, status: str | None = "active") -> list[Camera]:
        """List non-deleted cameras, optionally filtered by operational status."""
        stmt = select(Camera).where(Camera.not_deleted())
        if status is not None:
            stmt = stmt.where(Camera.status == status)
        stmt = stmt.order_by(Camera.camera_id.asc())
        return list(self.session.scalars(stmt).all())

    def list_active_counting_lines(self, camera_id: int) -> list[CountingLine]:
        """List active counting lines (`deactivated_at IS NULL`) for a non-deleted camera."""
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

    def register_camera_with_default_line(
        self,
        *,
        name: str,
        source_type: str,
        location: str | None = None,
        rtsp_url: str | None = None,
        resolution_width: int = 1280,
        resolution_height: int = 720,
    ) -> tuple[Camera, CountingLine]:
        """Create an active `rtsp` or `file` `Camera` with a default horizontal `CountingLine` (`[REQ-015-02]`)."""
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("Camera name is required.")
        src_type = str(source_type or "").strip().lower()
        if src_type not in {"rtsp", "file"}:
            raise ValueError("source_type must be 'rtsp' or 'file'.")
        clean_rtsp = str(rtsp_url or "").strip() or None
        if src_type == "rtsp":
            if not clean_rtsp or not clean_rtsp.lower().startswith("rtsp://"):
                raise ValueError("RTSP camera requires an rtsp:// stream URL.")
            if "@" in clean_rtsp.split("://", 1)[1].split("/", 1)[0]:
                raise ValueError(
                    "rtsp_url must not embed credentials; configure CAMERA_RTSP_USER/PASSWORD in .env."
                )
        else:
            clean_rtsp = None

        existing = self.get_active_camera_by_name(clean_name)
        if existing is not None:
            raise ValueError(f"Active camera {clean_name!r} already exists.")

        w = max(64, int(resolution_width or 1280))
        h = max(64, int(resolution_height or 720))
        cam = Camera(
            name=clean_name,
            location=str(location or "").strip() or None,
            source_type=src_type,
            rtsp_url=clean_rtsp,
            resolution_width=w,
            resolution_height=h,
            status="active",
        )
        self.session.add(cam)
        self.session.flush()

        line = CountingLine(
            camera_id=int(cam.camera_id),
            name=f"{clean_name}_line",
            frame_width=w,
            frame_height=h,
            coordinates=[
                {"x": int(round(w * 0.12)), "y": int(round(h * 0.58))},
                {"x": int(round(w * 0.88)), "y": int(round(h * 0.58))},
            ],
            in_direction="negative",
        )
        self.session.add(line)
        self.session.flush()
        return cam, line

    # ------------------------------------------------------------------
    # ModelVersion registry & routing queries
    # ------------------------------------------------------------------
    def get_model_version(self, model_id: int) -> ModelVersion | None:
        """Fetch a `ModelVersion` by primary key."""
        return self.session.get(ModelVersion, int(model_id))

    def get_detector_model(self, model_id: int) -> ModelVersion | None:
        """Fetch a `ModelVersion` only when `kind == 'detector'`."""
        row = self.session.get(ModelVersion, int(model_id))
        if row is None or row.kind != "detector":
            return None
        return row

    def get_latest_model_by_kind(
        self, kind: str, *, ascending: bool = False
    ) -> ModelVersion | None:
        """Fetch newest (or oldest when `ascending=True`) `ModelVersion` for `kind`."""
        order_col = ModelVersion.model_id.asc() if ascending else ModelVersion.model_id.desc()
        return self.session.scalar(
            select(ModelVersion).where(ModelVersion.kind == kind).order_by(order_col)
        )

    def find_latest_detector_by_name(
        self,
        name: str,
        *,
        version: str | None = None,
        exclude_dry_run: bool = False,
        repo_root: Path | None = None,
        weight_variant: str | None = None,
    ) -> ModelVersion | None:
        """Fetch newest valid detector `ModelVersion` matching `name` (`[REQ-018.1-04]`).

        When `exclude_dry_run=True`, skips `config.dry_run=True` placeholder checkpoints.
        When `repo_root` is provided, skips custom/fine-tuned checkpoints whose `.pt` file is
        missing on disk (official pretrained `yolov8{n,s,m}.pt` rows remain eligible).
        When `weight_variant` is `'pretrained'` or `'finetuned'`, filters accordingly.
        """
        stmt = select(ModelVersion).where(
            ModelVersion.kind == "detector",
            ModelVersion.name == name,
        )
        if version:
            stmt = stmt.where(ModelVersion.version == version)
        candidates = list(self.session.scalars(stmt.order_by(ModelVersion.model_id.desc())).all())
        if not candidates:
            return None

        variant = (weight_variant or "").strip().lower() or None
        official_scales = {"yolov8n", "yolov8s", "yolov8m"}
        root_path = Path(repo_root).resolve() if repo_root is not None else None

        def _is_dry_run_cfg(cfg_dict: dict[str, Any]) -> bool:
            raw_dr = cfg_dict.get("dry_run", False)
            if isinstance(raw_dr, str):
                return raw_dr.strip().lower() in {"1", "true", "yes"}
            return bool(raw_dr)

        def _is_pretrained_row(mv: ModelVersion, cfg_dict: dict[str, Any]) -> bool:
            if mv.status != "pretrained":
                return False
            has_training_provenance = (
                mv.training_job_id is not None
                or mv.dataset_id is not None
                or mv.parent_model_id is not None
                or bool(cfg_dict.get("epochs"))
                or bool(cfg_dict.get("data_yaml"))
                or bool(cfg_dict.get("run_dir"))
                or (cfg_dict.get("dry_run") is not None)
            )
            return not has_training_provenance

        for row in candidates:
            cfg = row.config if isinstance(row.config, dict) else {}
            if exclude_dry_run and not version and _is_dry_run_cfg(cfg):
                continue
            is_pretrained = _is_pretrained_row(row, cfg)
            if variant == "pretrained" and not is_pretrained:
                continue
            if variant == "finetuned" and is_pretrained:
                continue
            if root_path is not None and row.weights_path:
                w_rel = str(row.weights_path).strip().replace("\\", "/")
                is_official_pretrained = (
                    is_pretrained
                    and row.name in official_scales
                    and Path(w_rel).name == f"{row.name}.pt"
                )
                if not is_official_pretrained:
                    w_abs = (root_path / w_rel).resolve()
                    if (
                        (root_path not in w_abs.parents and w_abs != root_path)
                        or not w_abs.is_file()
                    ):
                        continue
            return row
        return None

    def ensure_pretrained_detector_model(
        self,
        name: str,
        *,
        weights_path: str | None = None,
        version: str = "8.1-coco-fp32",
        config: dict[str, Any] | None = None,
    ) -> ModelVersion:
        """Return an existing COCO-pretrained detector row for `name` or register one cleanly (`[REQ-018.1-04]`)."""
        existing = self.find_latest_detector_by_name(
            name, exclude_dry_run=True, weight_variant="pretrained"
        )
        if existing is not None:
            return existing

        eff_weights = weights_path or f"models/weights/{name}.pt"
        eff_version = version
        suffix_idx = 0
        while (
            self.session.scalar(
                select(ModelVersion.model_id).where(
                    ModelVersion.name == name, ModelVersion.version == eff_version
                )
            )
            is not None
        ):
            suffix_idx += 1
            eff_version = (
                f"{version}-pretrained"
                if suffix_idx == 1
                else f"{version}-pretrained-{suffix_idx}"
            )

        meta = {
            "imgsz": 640,
            "conf_threshold": 0.25,
            "iou_threshold": 0.45,
            "device": "auto",
            "half": False,
            "source": "coco_pretrained",
        }
        if config:
            meta.update(config)
        meta["half"] = False

        row = ModelVersion(
            name=name,
            version=eff_version,
            kind="detector",
            framework="ultralytics",
            weights_path=eff_weights,
            config=meta,
            status="pretrained",
        )
        self.session.add(row)
        self.session.flush()
        return row

    def find_latest_tracker_by_name(self, name: str) -> ModelVersion | None:
        """Fetch newest tracker `ModelVersion` matching `name`."""
        return self.session.scalar(
            select(ModelVersion)
            .where(ModelVersion.kind == "tracker", ModelVersion.name == name)
            .order_by(ModelVersion.model_id.desc())
        )

    def list_model_versions(self, *, kind: str | None = None) -> list[ModelVersion]:
        """List `ModelVersion` rows ordered newest-first, optionally filtered by `kind`."""
        stmt = select(ModelVersion)
        if kind is not None:
            stmt = stmt.where(ModelVersion.kind == kind)
        stmt = stmt.order_by(ModelVersion.model_id.desc())
        return list(self.session.scalars(stmt).all())

    def update_model_config(
        self, model_id: int, updates: dict[str, Any]
    ) -> ModelVersion | None:
        """Merge `updates` into `ModelVersion.config` JSON dictionary."""
        row = self.session.get(ModelVersion, int(model_id))
        if row is None:
            return None
        cfg = dict(row.config or {})
        cfg.update(updates)
        row.config = cfg
        self.session.flush()
        return row

    def upsert_trained_model_version(
        self,
        *,
        scale: str,
        version: str,
        weights_path: str,
        train_meta: dict[str, Any],
        dataset_id: int | None = None,
        training_job_id: int | None = None,
        parent_model_id: int | None = None,
        weights_sha256: str | None = None,
        create_new_version: bool = False,
    ) -> ModelVersion:
        """Insert or update a trained detector `ModelVersion` row."""
        row: ModelVersion | None = None
        if not create_new_version:
            row = self.session.scalar(
                select(ModelVersion).where(
                    ModelVersion.name == scale,
                    ModelVersion.version == version,
                )
            )
        if row is None:
            row = ModelVersion(
                name=scale,
                version=version,
                kind="detector",
                framework="ultralytics",
                weights_path=weights_path,
                config=train_meta,
                training_job_id=training_job_id,
                dataset_id=dataset_id,
                parent_model_id=parent_model_id,
                weights_sha256=weights_sha256,
                status="candidate" if training_job_id is not None else "pretrained",
            )
            self.session.add(row)
        else:
            row.kind = "detector"
            row.framework = "ultralytics"
            row.weights_path = weights_path
            row.config = train_meta
            if training_job_id is not None:
                row.training_job_id = training_job_id
            if dataset_id is not None:
                row.dataset_id = dataset_id
            if weights_sha256 is not None:
                row.weights_sha256 = weights_sha256
        self.session.flush()
        return row

    # ------------------------------------------------------------------
    # Pipeline run lifecycle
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
        self._require_active_camera(camera_id)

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
        if metrics:
            merged_params = dict(run.params) if isinstance(run.params, dict) else {}
            merged_params.update(metrics)
            run.params = merged_params
        self.session.flush()
        return run

    def list_recent_pipeline_runs(self, *, limit: int = 10) -> list[PipelineRun]:
        """List newest `PipelineRun` rows up to `limit`."""
        return list(
            self.session.scalars(
                select(PipelineRun).order_by(PipelineRun.run_id.desc()).limit(limit)
            ).all()
        )

    def list_pipeline_runs_with_camera(
        self, *, limit: int = 25
    ) -> list[tuple[PipelineRun, str | None]]:
        """List recent `PipelineRun` rows outer-joined with `Camera.name`."""
        stmt = (
            select(PipelineRun, Camera.name)
            .outerjoin(Camera, PipelineRun.camera_id == Camera.camera_id)
            .order_by(PipelineRun.run_id.desc())
            .limit(limit)
        )
        return [(row[0], row[1]) for row in self.session.execute(stmt).all()]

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
        """Persist an IN/OUT crossing event at most once per (track_id, line_id)."""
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
    # 3NF Dashboard read & aggregation queries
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
                Track.pipeline_run_id,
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
                "pipeline_run_id": int(row.pipeline_run_id),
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

        row_stmt = _apply_joins(
            select(
                DetectionEvent.event_id,
                DetectionEvent.event_timestamp,
                DetectionEvent.direction,
                DetectionEvent.frame_index,
                DetectionEvent.video_time_s,
                DetectionEvent.confidence_score,
                Track.pipeline_run_id,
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
                "pipeline_run_id": int(row.pipeline_run_id),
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
