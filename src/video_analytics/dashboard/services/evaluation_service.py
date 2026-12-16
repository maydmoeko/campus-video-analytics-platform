"""4-Gate model evaluation and E1-E4 thesis experiment export service."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from video_analytics.common.config import (
    VALID_YOLO_SCALES,
    ConfigValidationError,
    load_model_config,
)
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.dashboard.services.routing_service import ModelRoutingService
from video_analytics.dashboard.services.session_service import VideoSessionService
from video_analytics.dataset.count_events import load_expected_counts_from_csv
from video_analytics.detection.photometric import validate_synthetic_low_light_gamma
from video_analytics.detection.yolo_detector import DetectorProtocol, YOLODetector
from video_analytics.evaluation.gate_runner import (
    GateEvaluationRunner,
    load_mot11_gt_sequence,
)
from video_analytics.evaluation.thesis_export import summarize_experiment_runs
from video_analytics.storage.repositories import AnalyticsRepository


class EvaluationService:
    """Typed service for Gate T1-T4 certification and E1-E4 summaries."""

    def __init__(
        self,
        ctx: ServiceContext,
        routing: ModelRoutingService,
        sessions: VideoSessionService,
    ) -> None:
        self.ctx = ctx
        self.routing = routing
        self.sessions = sessions

    def load_benchmark_context(self) -> dict[str, Any]:
        """Fetch recent `EvaluationRun`, `ModelVersion`, and `v_count_validations` rows."""
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            models = repo.list_model_versions()
            eval_runs = repo.list_recent_evaluation_runs(limit=25)
            count_validations = repo.list_recent_count_validations_view(limit=30)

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
            "routing_ctx": self.routing.get_model_routing_context(),
            "available_clips": self.sessions.list_available_clips(),
        }

    def _list_repo_gt_files(self) -> tuple[list[str], list[str]]:
        """Discover local MOT 1.1 `gt.txt` files and `counts/*.csv` sidecars inside `repo_root`."""
        root = self.ctx.repo_root.resolve()
        mot_dir = root / "data" / "tracking_gt"
        mot_files: list[str] = []
        if mot_dir.is_dir():
            for p in sorted(mot_dir.rglob("*.txt")):
                if p.is_file():
                    mot_files.append(p.relative_to(root).as_posix())
        counts_dir = self.ctx.paths.campus6_dir / "counts"
        csv_files: list[str] = []
        if counts_dir.is_dir():
            for p in sorted(counts_dir.glob("*.csv")):
                if p.is_file():
                    csv_files.append(p.relative_to(root).as_posix())
        return mot_files, csv_files

    def _resolve_confined_repo_file(self, rel_path: str, *, label: str) -> Path:
        root = self.ctx.repo_root.resolve()
        cand = (root / str(rel_path).strip()).resolve()
        if root not in cand.parents or not cand.is_file():
            raise ConfigValidationError(f"{label} must be an existing file inside the workspace.")
        return cand

    def load_evaluation_context(self) -> dict[str, Any]:
        """Lightweight evaluation context omitting unused `eval_runs` queries."""
        mot_files, csv_files = self._list_repo_gt_files()
        return {
            "routing_ctx": self.routing.get_model_routing_context(),
            "available_clips": self.sessions.list_available_clips(),
            "available_tracking_gts": mot_files,
            "available_count_csvs": csv_files,
        }

    def run_testing_gates(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute the 4-Gate Testing Suite (`T1..T4`) on a candidate `ModelVersion`."""
        raw_det_id = (
            payload.get("detector_model_id")
            or self.ctx.lifecycle_config.model_routing.evaluation_candidate_model_id
            or self.ctx.orchestrator.detector_model_id
        )
        det_id = int(raw_det_id)

        with self.ctx.db_scope() as session:
            det_row = AnalyticsRepository(session).get_detector_model(det_id)
            if det_row is None:
                raise ConfigValidationError(f"Detector model_id={det_id} not found.")
            det_scale = det_row.name if det_row.name in VALID_YOLO_SCALES else "yolov8s"
            det_weights = det_row.weights_path or f"models/weights/{det_scale}.pt"

        if self.ctx.detector_override is not None:
            detector: DetectorProtocol = self.ctx.detector_override
        else:
            base_mcfg = load_model_config(self.ctx.repo_root / "configs" / "model.yaml")
            detector = YOLODetector(
                replace(base_mcfg, scale=det_scale, weights_path=det_weights, half=False),
                repo_root=self.ctx.repo_root,
            )

        clip_ref = str(payload.get("clip_ref") or "").strip() or None
        if clip_ref is None:
            clips = self.sessions.list_available_clips()
            clip_ref = clips[0] if clips else None

        native_fps = float(
            payload.get("native_fps") or self.ctx.lifecycle_config.fps_profile.native_fps
        )
        raw_expected = payload.get("expected_counts") or []
        expected_map: dict[tuple[int, str], int] | None = None
        raw_count_csv = str(payload.get("count_events_csv") or "").strip()
        if raw_count_csv:
            csv_abs = self._resolve_confined_repo_file(raw_count_csv, label="count_events_csv")
            try:
                expected_map = load_expected_counts_from_csv(csv_abs)
            except ValueError as exc:
                raise ConfigValidationError(str(exc)) from exc
        if isinstance(raw_expected, list) and raw_expected:
            expected_map = dict(expected_map or {})
            for item in raw_expected:
                cid = int(item["class_id"])
                direction = str(item["direction"]).upper()
                expected_map[(cid, direction)] = int(item["gt"])

        raw_seq_gt = payload.get("sequence_gt_tracks")
        seq_gt_tracks: list[list[tuple[int, int, tuple[float, float, float, float]]]] | None = None
        raw_mot_path = str(payload.get("tracking_gt_path") or "").strip()
        if raw_mot_path:
            mot_abs = self._resolve_confined_repo_file(raw_mot_path, label="tracking_gt_path")
            seq_gt_tracks = load_mot11_gt_sequence(mot_abs)
        elif isinstance(raw_seq_gt, list) and raw_seq_gt:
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

        raw_max_frames = payload.get("max_frames")
        max_frames_val: int | None = None
        if raw_max_frames not in (None, ""):
            try:
                max_frames_val = max(1, int(raw_max_frames))
            except (TypeError, ValueError) as exc:
                raise ConfigValidationError("max_frames must be a positive integer.") from exc

        raw_gamma = payload.get("synthetic_low_light_gamma")
        synth_gamma: float | None = None
        if raw_gamma not in (None, ""):
            try:
                synth_gamma = validate_synthetic_low_light_gamma(float(raw_gamma))
            except (TypeError, ValueError) as exc:
                raise ConfigValidationError(str(exc)) from exc

        exp_code_raw = str(payload.get("experiment_code") or "").strip().upper() or None
        host_hw = detect_host_hardware()
        runner = GateEvaluationRunner(
            session_factory=self.ctx.session_factory,
            repo_root=self.ctx.repo_root,
            promotion_thresholds=self.ctx.lifecycle_config.promotion_gates,
        )
        return runner.run_all_gates(
            detector=detector,
            detector_model_id=det_id,
            tracker_model_id=self.ctx.orchestrator.tracker_model_id,
            camera_id=self.ctx.orchestrator.camera_id,
            sequence_gt_tracks=seq_gt_tracks,
            expected_counts=expected_map,
            clip_ref=clip_ref,
            native_fps=native_fps,
            max_frames=max_frames_val,
            experiment_code=exp_code_raw,
            gpu_name=host_hw.gpu_name,
            photometric=self.ctx.orchestrator.photometric,
            roi_polygon_norm=self.ctx.orchestrator.roi_polygon_norm,
            min_box_area_px=self.ctx.orchestrator.min_box_area_px,
            max_aspect_ratio=self.ctx.orchestrator.max_aspect_ratio,
            synthetic_low_light_gamma=synth_gamma,
        )

    def list_experiments_summary(
        self, *, experiment_code: str | None = None, dataset_id: int | None = None
    ) -> list[dict[str, Any]]:
        """Fetch DB-backed E1-E4 experiment rows for `/experiments` and exports."""
        with self.ctx.db_scope() as session:
            return summarize_experiment_runs(
                session,
                experiment_code=experiment_code,
                dataset_id=dataset_id,
            )


EvaluationServiceMixin = EvaluationService
