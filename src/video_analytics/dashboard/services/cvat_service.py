"""CPU CVAT task lifecycle, pre-labeling, YOLO bundle export, and QA import service mixin."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import select

from video_analytics.common.config import load_model_config
from video_analytics.dataset.cvat_bridge import (
    CvatBridge,
    compute_prelabel_qa_metrics,
    import_cvat_yolo_zip,
    prelabel_task_frames,
)
from video_analytics.detection.yolo_detector import DetectorProtocol, YOLODetector
from video_analytics.storage.models import AnnotationTask, ModelVersion, VideoClip, VideoSession
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import session_scope


class CvatAnnotationServiceMixin:
    """Service methods bridging Domain 2 annotation tasks with local CPU CVAT."""

    def list_annotation_tasks(self) -> list[dict[str, Any]]:
        """Return Domain 2 `AnnotationTask` rows with session/clip context."""
        with session_scope(self.session_factory) as session:
            tasks = session.scalars(
                select(AnnotationTask).order_by(AnnotationTask.task_id.desc())
            ).all()
            sess_map = {
                int(s.session_id): s.session_code
                for s in session.scalars(select(VideoSession)).all()
            }
            clip_map = {
                int(c.clip_id): c.file_path
                for c in session.scalars(select(VideoClip)).all()
            }
            return [
                {
                    "task_id": int(t.task_id),
                    "session_id": int(t.session_id),
                    "session_code": sess_map.get(int(t.session_id), f"#{t.session_id}"),
                    "clip_id": int(t.clip_id),
                    "clip_path": clip_map.get(int(t.clip_id), ""),
                    "dataset_id": t.dataset_id,
                    "split_purpose": t.split_purpose,
                    "status": t.status,
                    "cvat_task_id": t.cvat_task_id,
                    "cvat_project_name": t.cvat_project_name,
                    "prelabel_model_id": t.prelabel_model_id,
                    "prelabel_used_sahi": bool(t.prelabel_used_sahi),
                    "frame_count": t.frame_count,
                    "labeled_frames": t.labeled_frames,
                    "box_count": t.box_count,
                    "precision_prelabel": t.precision_prelabel,
                    "recall_prelabel": t.recall_prelabel,
                    "edit_rate_union": t.edit_rate_union,
                    "fn_added_rate": t.fn_added_rate,
                    "fp_deleted_rate": t.fp_deleted_rate,
                    "iaa_f1_50": t.iaa_f1_50,
                    "iaa_cohen_kappa": t.iaa_cohen_kappa,
                }
                for t in tasks
            ]

    def create_annotation_task_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a Domain 2 `AnnotationTask` bound to a session and clip."""
        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            task = repo.create_annotation_task(
                session_id=int(payload["session_id"]),
                clip_id=int(payload["clip_id"]),
                split_purpose=str(payload.get("split_purpose") or "train").strip().lower(),
                dataset_id=(
                    int(payload["dataset_id"])
                    if payload.get("dataset_id") is not None
                    else None
                ),
                cvat_task_id=(
                    int(payload["cvat_task_id"])
                    if payload.get("cvat_task_id") is not None
                    else None
                ),
                cvat_project_name=str(payload.get("cvat_project_name") or "").strip() or None,
            )
            if payload.get("frame_count") is not None:
                task.frame_count = int(payload["frame_count"])
                session.flush()
            return {
                "task_id": int(task.task_id),
                "split_purpose": task.split_purpose,
                "status": task.status,
                "cvat_project_name": task.cvat_project_name,
                "frame_count": task.frame_count,
            }

    def _stage_task_frames_dir(
        self, task_id: int, images: Sequence[str] | None = None
    ) -> Path:
        """Return task-isolated frame directory (staging selected images from `campus6/images`)."""
        task_frames_dir = (
            self.repo_root / "data" / "annotations" / "tasks" / f"task_{task_id}" / "frames"
        )
        src_images_dir = self.repo_root / "data" / "datasets" / "campus6" / "images"
        if images:
            task_frames_dir.mkdir(parents=True, exist_ok=True)
            for name in images:
                clean = Path(str(name)).name
                src_p = src_images_dir / clean
                if src_p.is_file():
                    shutil.copy2(src_p, task_frames_dir / clean)
            return task_frames_dir
        if task_frames_dir.is_dir() and any(task_frames_dir.iterdir()):
            return task_frames_dir
        return src_images_dir

    def _resolve_prelabel_detector(self, payload: dict[str, Any]) -> DetectorProtocol:
        if self._pre_annotator_override is not None:
            return self._pre_annotator_override
        if self._detector_override is not None:
            return self._detector_override
        scale = str(
            payload.get("model_scale")
            or self.lifecycle_config.model_routing.pre_annotation_model
        )
        base_mcfg = load_model_config(self.repo_root / "configs" / "model.yaml")
        from dataclasses import replace

        return YOLODetector(
            replace(base_mcfg, scale=scale, weights_path=f"models/weights/{scale}.pt", half=False),
            repo_root=self.repo_root,
        )

    def prelabel_annotation_task(
        self, task_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Run offline COCO/SAHI pre-labeling into immutable task snapshot (blocked on `test`)."""
        images = payload.get("images")
        selected = [str(x) for x in images] if isinstance(images, list) and images else None
        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is None:
                raise ValueError(f"task_id={task_id} not found")
            if task.split_purpose == "test":
                raise ValueError(
                    "Pre-labeling is strictly forbidden on split_purpose='test' tasks."
                )
            split_purpose = task.split_purpose
            det_row = session.scalar(
                select(ModelVersion)
                .where(ModelVersion.kind == "detector")
                .order_by(ModelVersion.model_id.asc())
            )
            pre_model_id = (
                int(payload["prelabel_model_id"])
                if payload.get("prelabel_model_id") is not None
                else (int(det_row.model_id) if det_row is not None else None)
            )

        frames_dir = self._stage_task_frames_dir(task_id, selected)
        snap_rel = f"data/annotations/prelabels/task_{task_id}"
        snap_abs = self.repo_root / snap_rel
        use_sahi = bool(payload.get("use_sahi", False))
        conf_thr = float(payload.get("conf_threshold", 0.25))

        summary = prelabel_task_frames(
            frames_dir=frames_dir,
            snapshot_dir=snap_abs,
            detector=self._resolve_prelabel_detector(payload),
            split_purpose=split_purpose,
            use_sahi=use_sahi,
            conf_threshold=conf_thr,
        )

        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is not None:
                task.prelabel_model_id = pre_model_id
                task.prelabel_used_sahi = use_sahi
                task.prelabel_snapshot_dir = snap_rel
                task.frame_count = int(summary["frames_processed"])
                task.status = "prelabeled"

        return {
            "task_id": int(task_id),
            "status": "prelabeled",
            "snapshot_dir": snap_rel,
            **summary,
        }

    def export_annotation_task_cvat_zip(
        self, task_id: int, *, images: Sequence[str] | None = None
    ) -> Path:
        """Build downloadable Ultralytics YOLO 1.0 ZIP bundle for local CVAT upload."""
        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is None:
                raise ValueError(f"task_id={task_id} not found")
            split_name = task.split_purpose if task.split_purpose in {"train", "val", "test"} else "train"
            snap_rel = task.prelabel_snapshot_dir

        frames_dir = self._stage_task_frames_dir(task_id, images)
        labels_dir = (self.repo_root / snap_rel) if snap_rel else None
        out_rel = f"data/annotations/exports/task_{task_id}_yolo.zip"
        out_abs = self.repo_root / out_rel
        bridge = CvatBridge(repo_root=self.repo_root)
        bridge.export_yolo_bundle(
            frames_dir=frames_dir,
            out_zip_path=out_abs,
            labels_dir=labels_dir,
            split_name=split_name,
        )

        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is not None:
                task.cvat_export_zip_path = out_rel
                if task.status in {"pending_extract", "prelabeled"}:
                    task.status = "in_cvat"
        return out_abs

    def import_annotation_task_cvat_zip(
        self, task_id: int, *, zip_bytes: bytes | None = None, zip_rel_path: str | None = None
    ) -> dict[str, Any]:
        """Validate imported CVAT YOLO ZIP through 4 gates and compute Hungarian QA telemetry."""
        with session_scope(self.session_factory) as session:
            task = session.get(AnnotationTask, int(task_id))
            if task is None:
                raise ValueError(f"task_id={task_id} not found")
            snap_rel = task.prelabel_snapshot_dir

        if zip_bytes is not None:
            zip_abs = (
                self.repo_root / "data" / "annotations" / "imports" / f"task_{task_id}_import.zip"
            )
            zip_abs.parent.mkdir(parents=True, exist_ok=True)
            zip_abs.write_bytes(zip_bytes)
        elif zip_rel_path:
            zip_abs = self._resolve_repo_rel_path(zip_rel_path)
        else:
            raise ValueError("Provide a CVAT ZIP file upload or relative zip_path.")

        frames_dir = self._stage_task_frames_dir(task_id, None)
        expected_stems = {
            p.stem
            for p in frames_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        }
        human_dir = self.repo_root / "data" / "annotations" / "human" / f"task_{task_id}"
        imp_res = import_cvat_yolo_zip(
            zip_path=zip_abs,
            dest_labels_dir=human_dir,
            expected_stems=expected_stems,
        )

        campus_lbls = self.repo_root / "data" / "datasets" / "campus6" / "labels"
        campus_lbls.mkdir(parents=True, exist_ok=True)
        for txt_p in human_dir.glob("*.txt"):
            shutil.copy2(txt_p, campus_lbls / txt_p.name)

        qa_summary: dict[str, Any] = {
            "box_count": int(imp_res["accepted_boxes"]),
            "empty_negative_frames": int(imp_res["empty_negative_frames"]),
            "precision_prelabel": None,
            "recall_prelabel": None,
            "edit_rate_union": None,
            "fn_added_rate": None,
            "fp_deleted_rate": None,
        }
        if snap_rel and (self.repo_root / snap_rel).is_dir():
            qa = compute_prelabel_qa_metrics(
                prelabel_dir=self.repo_root / snap_rel,
                human_dir=human_dir,
            )
            qa_summary.update(qa)

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            repo.update_annotation_task_qa(
                int(task_id),
                status="imported",
                labeled_frames=int(imp_res["accepted_frames"]),
                box_count=int(imp_res["accepted_boxes"]),
                precision_prelabel=qa_summary["precision_prelabel"],
                recall_prelabel=qa_summary["recall_prelabel"],
                edit_rate_union=qa_summary["edit_rate_union"],
                fn_added_rate=qa_summary["fn_added_rate"],
                fp_deleted_rate=qa_summary["fp_deleted_rate"],
            )

        self.vault.invalidate_cache()
        return {
            "task_id": int(task_id),
            "status": "imported",
            "labeled_frames": int(imp_res["accepted_frames"]),
            "empty_negative_frames": int(imp_res["empty_negative_frames"]),
            "quarantined": imp_res["quarantined"],
            "qa_metrics": qa_summary,
        }
