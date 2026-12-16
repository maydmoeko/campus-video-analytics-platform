"""Domain 2 Dataset repository: sessions, clips, datasets, splits & CVAT tasks (`[REQ-011-02]`)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime
import hashlib

from sqlalchemy import delete, func, select

from video_analytics.storage.models import (
    AnnotationTask,
    Dataset,
    DatasetSplit,
    VideoClip,
    VideoSession,
    utcnow,
)
from video_analytics.storage.repositories.base import (
    BaseRepository,
    _VALID_SPLIT_PURPOSES,
    _VALID_TASK_STATUSES,
    _ensure_utc,
)


class DatasetRepository(BaseRepository):
    """Data-access methods for Domain 2 sessions, clips, curated datasets, and CVAT tasks."""

    # ------------------------------------------------------------------
    # Video sessions & clips
    # ------------------------------------------------------------------
    def get_active_video_session(self, session_id: int) -> VideoSession | None:
        """Fetch a non-deleted `VideoSession` by primary key."""
        vs = self.session.get(VideoSession, int(session_id))
        if vs is None or vs.deleted_at is not None:
            return None
        return vs

    def list_active_video_sessions(self) -> list[VideoSession]:
        """List non-deleted `VideoSession` rows ordered newest-first."""
        return list(
            self.session.scalars(
                select(VideoSession)
                .where(VideoSession.not_deleted())
                .order_by(VideoSession.session_id.desc())
            ).all()
        )

    def list_video_sessions_by_ids(
        self, session_ids: Iterable[int]
    ) -> list[VideoSession]:
        """Batch-fetch `VideoSession` rows matching `session_ids`."""
        ids = [int(sid) for sid in session_ids]
        if not ids:
            return []
        return list(
            self.session.scalars(
                select(VideoSession).where(VideoSession.session_id.in_(ids))
            ).all()
        )

    def list_all_clip_file_paths(self) -> set[str]:
        """Return normalized POSIX `file_path` strings for all registered `VideoClip` rows."""
        return {
            str(p).replace("\\", "/")
            for p in self.session.scalars(select(VideoClip.file_path)).all()
        }

    def list_clips_by_session_ids(
        self, session_ids: Iterable[int]
    ) -> list[VideoClip]:
        """Batch-fetch `VideoClip` rows belonging to `session_ids` ordered by `clip_id`."""
        ids = [int(sid) for sid in session_ids]
        if not ids:
            return []
        return list(
            self.session.scalars(
                select(VideoClip)
                .where(VideoClip.session_id.in_(ids))
                .order_by(VideoClip.clip_id.asc())
            ).all()
        )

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
        if camera_id is not None:
            self._require_active_camera(camera_id)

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

    # ------------------------------------------------------------------
    # Curated Datasets & Splits
    # ------------------------------------------------------------------
    def get_active_dataset(self, dataset_id: int) -> Dataset | None:
        """Fetch a non-deleted `Dataset` by primary key."""
        ds = self.session.get(Dataset, int(dataset_id))
        if ds is None or ds.deleted_at is not None:
            return None
        return ds

    def get_or_create_dataset_by_yaml(
        self,
        data_yaml_path: str,
        *,
        default_name: str = "campus6",
        default_version: str = "v1.0",
    ) -> Dataset:
        """Return existing non-deleted `Dataset` for `data_yaml_path` or create one."""
        rel_yaml = str(data_yaml_path).replace("\\", "/")
        ds = self.session.scalar(
            select(Dataset).where(
                Dataset.data_yaml_path == rel_yaml,
                Dataset.not_deleted(),
            )
        )
        if ds is None:
            eff_version = default_version
            collision = self.session.scalar(
                select(Dataset.dataset_id).where(
                    Dataset.name == default_name,
                    Dataset.version == eff_version,
                    Dataset.not_deleted(),
                )
            )
            if collision is not None:
                yaml_tag = hashlib.sha256(rel_yaml.encode("utf-8")).hexdigest()[:8]
                eff_version = f"{default_version}-{yaml_tag}"
                idx = 1
                while (
                    self.session.scalar(
                        select(Dataset.dataset_id).where(
                            Dataset.name == default_name,
                            Dataset.version == eff_version,
                            Dataset.not_deleted(),
                        )
                    )
                    is not None
                ):
                    idx += 1
                    eff_version = f"{default_version}-{yaml_tag}-{idx}"
            ds = Dataset(
                name=default_name,
                version=eff_version,
                data_yaml_path=rel_yaml,
            )
            self.session.add(ds)
            self.session.flush()
        return ds

    def list_active_datasets(self) -> list[Dataset]:
        """List all non-deleted `Dataset` versions ordered newest-first."""
        return list(
            self.session.scalars(
                select(Dataset)
                .where(Dataset.not_deleted())
                .order_by(Dataset.dataset_id.desc())
            ).all()
        )

    def count_dataset_splits_by_dataset(self) -> dict[int, dict[str, int]]:
        """Aggregate `train`/`val`/`test` counts per `dataset_id` via SQL `GROUP BY`."""
        stmt = select(
            DatasetSplit.dataset_id,
            DatasetSplit.split_type,
            func.count(DatasetSplit.split_id),
        ).group_by(DatasetSplit.dataset_id, DatasetSplit.split_type)

        splits_map: dict[int, dict[str, int]] = {}
        for ds_id, split_type, cnt in self.session.execute(stmt).all():
            bucket = splits_map.setdefault(
                int(ds_id), {"train": 0, "val": 0, "test": 0}
            )
            if split_type in bucket:
                bucket[str(split_type)] = int(cnt)
        return splits_map

    def list_dataset_session_ids(self, dataset_id: int) -> set[int]:
        """Return distinct non-null `session_id` values present in `DatasetSplit` for `dataset_id`."""
        return {
            int(sid)
            for sid in self.session.scalars(
                select(DatasetSplit.session_id).where(
                    DatasetSplit.dataset_id == int(dataset_id),
                    DatasetSplit.session_id.is_not(None),
                )
            ).all()
            if sid is not None
        }

    def replace_dataset_splits(
        self, dataset_id: int, staged_entities: Sequence[DatasetSplit]
    ) -> None:
        """Atomically replace `DatasetSplit` rows for `dataset_id`."""
        self.session.execute(
            delete(DatasetSplit).where(DatasetSplit.dataset_id == int(dataset_id))
        )
        self.session.add_all(list(staged_entities))
        self.session.flush()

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

    # ------------------------------------------------------------------
    # CVAT Annotation Tasks
    # ------------------------------------------------------------------
    def get_annotation_task(self, task_id: int) -> AnnotationTask | None:
        """Fetch an `AnnotationTask` by primary key."""
        return self.session.get(AnnotationTask, int(task_id))

    def list_annotation_tasks_with_context(
        self,
    ) -> list[tuple[AnnotationTask, str | None, str | None]]:
        """List `AnnotationTask` rows outer-joined with `VideoSession.session_code` and `VideoClip.file_path`."""
        stmt = (
            select(
                AnnotationTask,
                VideoSession.session_code,
                VideoClip.file_path,
            )
            .outerjoin(VideoSession, AnnotationTask.session_id == VideoSession.session_id)
            .outerjoin(VideoClip, AnnotationTask.clip_id == VideoClip.clip_id)
            .order_by(AnnotationTask.task_id.desc())
        )
        return [(row[0], row[1], row[2]) for row in self.session.execute(stmt).all()]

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
        frame_count: int | None = None,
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
            frame_count=frame_count,
        )
        self.session.add(task)
        self.session.flush()
        return task

    def mark_annotation_task_prelabeled(
        self,
        task_id: int,
        *,
        prelabel_model_id: int | None,
        use_sahi: bool,
        snapshot_dir: str,
        frame_count: int,
    ) -> AnnotationTask | None:
        """Record pre-label snapshot metadata and transition `AnnotationTask` to `prelabeled`."""
        task = self.session.get(AnnotationTask, int(task_id))
        if task is None:
            return None
        task.prelabel_model_id = prelabel_model_id
        task.prelabel_used_sahi = bool(use_sahi)
        task.prelabel_snapshot_dir = snapshot_dir
        task.frame_count = int(frame_count)
        task.status = "prelabeled"
        self.session.flush()
        return task

    def mark_annotation_task_exported(
        self, task_id: int, *, zip_rel_path: str
    ) -> AnnotationTask | None:
        """Record exported CVAT bundle path and transition to `in_cvat` if not yet imported."""
        task = self.session.get(AnnotationTask, int(task_id))
        if task is None:
            return None
        task.cvat_export_zip_path = zip_rel_path
        if task.status in {"pending_extract", "prelabeled"}:
            task.status = "in_cvat"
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
