"""Domain 3 Experiment repository: training jobs, hardware configs & E1..E4 benchmarks (`[REQ-011-02]`)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select, text

from video_analytics.storage.models import (
    CountValidation,
    Dataset,
    EvaluationMetricByClass,
    EvaluationRun,
    HardwareConfig,
    ModelVersion,
    TrainingJob,
    utcnow,
)
from video_analytics.storage.repositories.base import (
    BaseRepository,
    _HARDWARE_SPEC_FIELDS,
    _VALID_EVAL_SPLITS,
    _VALID_EXPERIMENT_CODES,
    _VALID_TRAINING_SCALES,
    _VALID_TRAINING_STATUSES,
)


class ExperimentRepository(BaseRepository):
    """Data-access methods for Domain 3 training jobs, hardware profiles, and E1..E4 benchmarks."""

    # ------------------------------------------------------------------
    # Training jobs
    # ------------------------------------------------------------------
    def get_training_job(self, job_id: int) -> TrainingJob | None:
        """Fetch a `TrainingJob` by primary key."""
        return self.session.get(TrainingJob, int(job_id))

    def get_running_training_job_id(
        self, *, exclude_job_id: int | None = None
    ) -> int | None:
        """Return `job_id` of any currently `running` `TrainingJob`, or `None`."""
        stmt = select(TrainingJob.job_id).where(TrainingJob.status == "running")
        if exclude_job_id is not None:
            stmt = stmt.where(TrainingJob.job_id != int(exclude_job_id))
        val = self.session.scalar(stmt)
        return int(val) if val is not None else None

    def list_running_training_job_pids(self) -> list[tuple[int, int | None]]:
        """Return `(job_id, pid)` pairs for all `running` `TrainingJob` records."""
        rows = self.session.execute(
            select(TrainingJob.job_id, TrainingJob.pid).where(
                TrainingJob.status == "running"
            )
        ).all()
        return [(int(r[0]), r[1]) for r in rows]

    def list_training_jobs(self, *, limit: int = 25) -> list[TrainingJob]:
        """List newest `TrainingJob` records up to `limit`."""
        return list(
            self.session.scalars(
                select(TrainingJob).order_by(TrainingJob.job_id.desc()).limit(limit)
            ).all()
        )

    def _ensure_no_active_training_job(self, *, exclude_job_id: int | None = None) -> None:
        active_id = self.get_running_training_job_id(exclude_job_id=exclude_job_id)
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
        allow_tensor_core_amp: bool = False,
        half: bool = False,
        status: str = "queued",
        pid: int | None = None,
    ) -> TrainingJob:
        """Queue or start a YOLOv8 training job (FP32 on Pascal; AMP allowed on Tensor-Core GPUs)."""
        if scale not in _VALID_TRAINING_SCALES:
            raise ValueError(f"scale must be one of {sorted(_VALID_TRAINING_SCALES)}")
        if epochs <= 0 or imgsz < 320 or batch <= 0:
            raise ValueError("Training requires epochs > 0, imgsz >= 320, batch > 0")
        if half or (amp and not allow_tensor_core_amp):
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
            amp=bool(amp),
            allow_tensor_core_amp=bool(allow_tensor_core_amp),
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

    def set_training_job_pid(self, job_id: int, pid: int) -> TrainingJob | None:
        """Attach spawned subprocess `pid` to `job_id`."""
        job = self.session.get(TrainingJob, int(job_id))
        if job is None:
            return None
        job.pid = int(pid)
        self.session.flush()
        return job

    def complete_training_job(
        self,
        job_id: int,
        *,
        results_csv_path: str | None,
        config_hash: str,
    ) -> TrainingJob | None:
        """Mark `job_id` as `completed` with final `results_csv_path` and `config_hash`."""
        job = self.session.get(TrainingJob, int(job_id))
        if job is None:
            return None
        job.status = "completed"
        job.results_csv_path = results_csv_path
        job.finished_at = utcnow()
        job.config_hash = config_hash
        self.session.flush()
        return job

    def fail_running_training_job(
        self, job_id: int, error_message: str
    ) -> TrainingJob | None:
        """Transition a `running` `TrainingJob` to `failed` with `error_message`."""
        job = self.session.get(TrainingJob, int(job_id))
        if job is None or job.status != "running":
            return None
        job.status = "failed"
        job.error_message = error_message
        job.finished_at = utcnow()
        self.session.flush()
        return job

    def cancel_running_training_job(
        self, job_id: int, *, reason: str = "Cancelled by Admin."
    ) -> TrainingJob | None:
        """Transition a `running` `TrainingJob` to `cancelled`."""
        job = self.session.get(TrainingJob, int(job_id))
        if job is None or job.status != "running":
            return None
        job.status = "cancelled"
        job.error_message = reason
        job.finished_at = utcnow()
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

    # ------------------------------------------------------------------
    # Hardware configs & E1..E4 evaluation benchmarks
    # ------------------------------------------------------------------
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

    def add_evaluation_class_metrics(
        self, run_id: int, rows: Sequence[dict[str, Any]]
    ) -> None:
        """Persist per-class detection breakdown rows (`evaluation_metrics_by_class`)."""
        for cm in rows:
            self.session.add(
                EvaluationMetricByClass(
                    run_id=int(run_id),
                    class_id=int(cm["class_id"]),
                    precision=cm.get("precision"),
                    recall=cm.get("recall"),
                    f1_score=cm.get("f1_score"),
                    map_50=cm.get("map_50"),
                    map_50_95=cm.get("map_50_95"),
                )
            )
        self.session.flush()

    def add_count_validations(
        self, run_id: int, rows: Sequence[dict[str, Any]]
    ) -> None:
        """Persist directional ground-truth vs. system count rows (`count_validations`)."""
        for cc in rows:
            self.session.add(
                CountValidation(
                    run_id=int(run_id),
                    class_id=int(cc["class_id"]),
                    direction=str(cc["direction"]),
                    manual_ground_truth_count=int(cc["manual_ground_truth_count"]),
                    system_output_count=int(cc["system_output_count"]),
                )
            )
        self.session.flush()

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

    def list_recent_evaluation_runs(self, *, limit: int = 25) -> list[EvaluationRun]:
        """List newest `EvaluationRun` records up to `limit`."""
        return list(
            self.session.scalars(
                select(EvaluationRun).order_by(EvaluationRun.run_id.desc()).limit(limit)
            ).all()
        )

    def list_recent_count_validations_view(
        self, *, limit: int = 30
    ) -> list[dict[str, Any]]:
        """Query `v_count_validations` view safely inside a SAVEPOINT (returning `[]` if absent)."""
        try:
            with self.session.begin_nested():
                rows = (
                    self.session.execute(
                        text(
                            "SELECT run_id, class_id, direction, manual_ground_truth_count, "
                            "system_output_count, accuracy_pct "
                            "FROM v_count_validations ORDER BY validation_id DESC LIMIT :lim"
                        ),
                        {"lim": max(1, int(limit))},
                    )
                    .mappings()
                    .all()
                )
            return [dict(r) for r in rows]
        except Exception:
            return []

    def load_experiment_summary_bundle(
        self,
        *,
        experiment_code: str | None = None,
        dataset_id: int | None = None,
        limit: int = 100,
    ) -> tuple[
        list[EvaluationRun],
        dict[int, ModelVersion],
        dict[int, Dataset],
        dict[int, HardwareConfig],
        dict[int, list[CountValidation]],
    ]:
        """Batch-load `EvaluationRun` rows and associated models, datasets, hardware configs, and count checks."""
        stmt = select(EvaluationRun)
        if experiment_code is not None:
            stmt = stmt.where(EvaluationRun.experiment_code == experiment_code)
        if dataset_id is not None:
            stmt = stmt.where(EvaluationRun.dataset_id == dataset_id)
        stmt = stmt.order_by(
            EvaluationRun.experiment_code.asc(),
            EvaluationRun.run_at.desc(),
            EvaluationRun.run_id.desc(),
        ).limit(limit)

        runs = list(self.session.scalars(stmt).all())
        if not runs:
            return [], {}, {}, {}, {}

        model_ids = {
            mid
            for r in runs
            for mid in (r.detector_model_id, r.tracker_model_id)
            if mid is not None
        }
        ds_ids = {r.dataset_id for r in runs if r.dataset_id is not None}
        cfg_ids = {r.config_id for r in runs if r.config_id is not None}
        run_ids = [int(r.run_id) for r in runs]

        models = (
            {
                int(m.model_id): m
                for m in self.session.scalars(
                    select(ModelVersion).where(ModelVersion.model_id.in_(model_ids))
                ).all()
            }
            if model_ids
            else {}
        )
        datasets = (
            {
                int(d.dataset_id): d
                for d in self.session.scalars(
                    select(Dataset).where(Dataset.dataset_id.in_(ds_ids))
                ).all()
            }
            if ds_ids
            else {}
        )
        configs = (
            {
                int(c.config_id): c
                for c in self.session.scalars(
                    select(HardwareConfig).where(HardwareConfig.config_id.in_(cfg_ids))
                ).all()
            }
            if cfg_ids
            else {}
        )
        counts_by_run: dict[int, list[CountValidation]] = defaultdict(list)
        for cv_row in self.session.scalars(
            select(CountValidation).where(CountValidation.run_id.in_(run_ids))
        ).all():
            counts_by_run[int(cv_row.run_id)].append(cv_row)

        return runs, models, datasets, configs, counts_by_run
