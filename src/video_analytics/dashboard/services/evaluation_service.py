"""4-Gate model evaluation and E1-E4 thesis experiment export service mixin."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select, text

from video_analytics.common.config import ConfigValidationError, VALID_YOLO_SCALES, load_model_config
from video_analytics.detection.yolo_detector import DetectorProtocol, YOLODetector
from video_analytics.evaluation.gate_runner import GateEvaluationRunner
from video_analytics.evaluation.thesis_export import summarize_experiment_runs
from video_analytics.storage.models import EvaluationRun, ModelVersion
from video_analytics.storage.session import session_scope


class EvaluationServiceMixin:
    """Service methods for Gate T1-T4 certification and E1-E4 summaries."""

    def load_benchmark_context(self) -> dict[str, Any]:
        """Fetch recent `EvaluationRun`, `ModelVersion`, and `v_count_validations` rows."""
        with session_scope(self.session_factory) as session:
            models = session.scalars(
                select(ModelVersion).order_by(ModelVersion.model_id.desc())
            ).all()
            eval_runs = session.scalars(
                select(EvaluationRun).order_by(EvaluationRun.run_id.desc()).limit(25)
            ).all()
            try:
                val_rows = session.execute(
                    text(
                        "SELECT run_id, class_id, direction, manual_ground_truth_count, "
                        "system_output_count, accuracy_pct "
                        "FROM v_count_validations ORDER BY validation_id DESC LIMIT 30"
                    )
                ).mappings().all()
                count_validations = [dict(r) for r in val_rows]
            except Exception:
                count_validations = []

            return {
                "models": [
                    {
                        "model_id": m.model_id,
                        "name": m.name,
                        "version": m.version,
                        "kind": m.kind,
                        "weights_path": m.weights_path,
                        "config": m.config or {},
                    }
                    for m in models
                ],
                "eval_runs": [
                    {
                        "run_id": r.run_id,
                        "experiment_code": r.experiment_code,
                        "clip_ref": r.clip_ref,
                        "precision": r.precision,
                        "recall": r.recall,
                        "f1_score": r.f1_score,
                        "map_50": r.map_50,
                        "map_50_95": r.map_50_95,
                        "mota": r.mota,
                        "idf1": r.idf1,
                        "id_switch_rate": r.id_switch_rate,
                        "avg_fps": r.avg_fps,
                        "latency_ms": r.latency_ms,
                        "run_at": r.run_at.isoformat(),
                    }
                    for r in eval_runs
                ],
                "count_validations": count_validations,
                "routing_ctx": self.get_model_routing_context(),
                "available_clips": self.list_available_clips(),
            }

    def load_evaluation_context(self) -> dict[str, Any]:
        """Lightweight evaluation context omitting unused `eval_runs`/`v_count_validations` queries (`[REQ-009-03]`)."""
        return {
            "routing_ctx": self.get_model_routing_context(),
            "available_clips": self.list_available_clips(),
        }

    def run_testing_gates(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute the 4-Gate Testing Suite (`T1..T4`) on a candidate `ModelVersion`."""
        from dataclasses import replace

        raw_det_id = (
            payload.get("detector_model_id")
            or self.lifecycle_config.model_routing.evaluation_candidate_model_id
            or self.orchestrator.detector_model_id
        )
        det_id = int(raw_det_id)

        with session_scope(self.session_factory) as session:
            det_row = session.get(ModelVersion, det_id)
            if det_row is None or det_row.kind != "detector":
                raise ConfigValidationError(f"Detector model_id={det_id} not found.")
            det_scale = det_row.name if det_row.name in VALID_YOLO_SCALES else "yolov8s"
            det_weights = det_row.weights_path or f"models/weights/{det_scale}.pt"

        if self._detector_override is not None:
            detector: DetectorProtocol = self._detector_override
        else:
            base_mcfg = load_model_config(self.repo_root / "configs" / "model.yaml")
            detector = YOLODetector(
                replace(base_mcfg, scale=det_scale, weights_path=det_weights, half=False),
                repo_root=self.repo_root,
            )

        clip_ref = str(payload.get("clip_ref") or "").strip() or None
        if clip_ref is None:
            clips = self.list_available_clips()
            clip_ref = clips[0] if clips else None

        native_fps = float(
            payload.get("native_fps") or self.lifecycle_config.fps_profile.native_fps
        )
        raw_expected = payload.get("expected_counts") or []
        expected_map: dict[tuple[int, str], int] | None = None
        if isinstance(raw_expected, list) and raw_expected:
            expected_map = {}
            for item in raw_expected:
                cid = int(item["class_id"])
                direction = str(item["direction"]).upper()
                expected_map[(cid, direction)] = int(item["gt"])

        raw_seq_gt = payload.get("sequence_gt_tracks")
        seq_gt_tracks: list[list[tuple[int, int, tuple[float, float, float, float]]]] | None = None
        if isinstance(raw_seq_gt, list) and raw_seq_gt:
            seq_gt_tracks = [
                [
                    (
                        int(item[0]),
                        int(item[1]),
                        (
                            float(item[2][0]),
                            float(item[2][1]),
                            float(item[2][2]),
                            float(item[2][3]),
                        ),
                    )
                    for item in frame_items
                ]
                for frame_items in raw_seq_gt
            ]

        runner = GateEvaluationRunner(
            session_factory=self.session_factory,
            repo_root=self.repo_root,
            promotion_thresholds=self.lifecycle_config.promotion_gates,
        )
        return runner.run_all_gates(
            detector=detector,
            detector_model_id=det_id,
            tracker_model_id=self.orchestrator.tracker_model_id,
            camera_id=self.orchestrator.camera_id,
            sequence_gt_tracks=seq_gt_tracks,
            expected_counts=expected_map,
            clip_ref=clip_ref,
            native_fps=native_fps,
            photometric=self.orchestrator.photometric,
            roi_polygon_norm=self.orchestrator.roi_polygon_norm,
            min_box_area_px=self.orchestrator.min_box_area_px,
            max_aspect_ratio=self.orchestrator.max_aspect_ratio,
        )

    def list_experiments_summary(
        self, *, experiment_code: str | None = None, dataset_id: int | None = None
    ) -> list[dict[str, Any]]:
        """Fetch DB-backed E1-E4 experiment rows for `/experiments` and exports."""
        with session_scope(self.session_factory) as session:
            return summarize_experiment_runs(
                session,
                experiment_code=experiment_code,
                dataset_id=dataset_id,
            )
