"""YOLOv8 hardware-safe training job orchestration, orphan recovery, and cancellation service."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from typing import Any
import uuid

from video_analytics.common.config import ConfigValidationError
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.common.logging import get_logger
from video_analytics.common.paths import get_repo_root
from video_analytics.common.process_lock import is_pid_running as _is_pid_running
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.dashboard.services.training_observability import (
    TrainingObservabilityService,
)
from video_analytics.storage.models import utcnow
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.session import session_scope
from video_analytics.training import (
    build_train_kwargs,
    compute_training_config_hash,
    invoke_train_script_in_process,
    resolve_git_commit,
    resolve_train_script_path,
)

logger = get_logger("dashboard.services.training")

VALID_PRECISION_MODES = frozenset({"auto", "fp32", "amp"})

_SCALE_TO_SHORT = {
    "n": "n",
    "s": "s",
    "m": "m",
    "yolov8n": "n",
    "yolov8s": "s",
    "yolov8m": "m",
}
_SCALE_TO_YOLO = {
    "n": "yolov8n",
    "s": "yolov8s",
    "m": "yolov8m",
    "yolov8n": "yolov8n",
    "yolov8s": "yolov8s",
    "yolov8m": "yolov8m",
}


class TrainingService:
    """Typed service for YOLOv8 training job scheduling, cancellation, and state tracking."""

    def __init__(
        self, ctx: ServiceContext, observability: TrainingObservabilityService
    ) -> None:
        self.ctx = ctx
        self.observability = observability
        self._training_thread: threading.Thread | None = None
        self._training_proc: subprocess.Popen[str] | None = None
        self._cancelled_job_ids: set[int] = set()
        self._training_state: dict[str, Any] = {
            "status": "idle",
            "job_id": None,
            "run_dir": None,
            "scale": None,
            "epochs": None,
            "dry_run": None,
            "updated_at": utcnow().isoformat(),
            "error": None,
        }

    def get_training_state(self) -> dict[str, Any]:
        """Return thread-safe snapshot of in-memory training status with zero DB queries."""
        with self.ctx.state_lock:
            return dict(self._training_state)

    def get_training_curves(self, job_id: int) -> dict[str, Any]:
        return self.observability.get_training_curves(job_id)

    def get_training_log(self, job_id: int, *, tail: int = 200) -> dict[str, Any]:
        return self.observability.get_training_log(job_id, tail=tail)

    def recover_orphaned_training_jobs(self) -> list[int]:
        """Mark stale `running` TrainingJobs whose OS PID is dead as `failed` on startup."""
        recovered: list[int] = []
        with session_scope(self.ctx.session_factory) as session:
            repo = AnalyticsRepository(session)
            running_rows = repo.list_running_training_job_pids()
            for j_id, j_pid in running_rows:
                if not _is_pid_running(j_pid):
                    repo.transition_training_job(
                        int(j_id),
                        status="failed",
                        error_message=(
                            f"Orphaned training job (pid={j_pid}) recovered as failed on startup."
                        ),
                    )
                    recovered.append(int(j_id))
        if recovered:
            logger.warning("Recovered orphaned training jobs on startup: %s", recovered)
        return recovered

    def list_training_jobs(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """Return recent Domain 3 `TrainingJob` records for Models -> Training UI."""
        now = utcnow()
        with self.ctx.db_scope() as session:
            jobs = AnalyticsRepository(session).list_training_jobs(limit=limit)
        out: list[dict[str, Any]] = []
        for j in jobs:
            dur: float | None = None
            if j.started_at is not None:
                end_dt = j.finished_at or (now if j.status == "running" else None)
                if end_dt is not None:
                    start_naive = j.started_at.replace(tzinfo=None)
                    end_naive = end_dt.replace(tzinfo=None)
                    dur = max(0.0, round((end_naive - start_naive).total_seconds(), 1))
            out.append(
                {
                    "job_id": int(j.job_id),
                    "dataset_id": int(j.dataset_id),
                    "scale": j.scale,
                    "yolo_scale": _SCALE_TO_YOLO.get(j.scale, f"yolov8{j.scale}"),
                    "epochs": int(j.epochs),
                    "imgsz": int(j.imgsz),
                    "batch": int(j.batch),
                    "seed": int(j.seed),
                    "rect": bool(j.rect),
                    "amp": bool(j.amp),
                    "half": bool(j.half),
                    "precision_label": "FP16/AMP" if j.amp else "FP32",
                    "status": j.status,
                    "pid": j.pid,
                    "run_dir": j.run_dir,
                    "results_csv_path": j.results_csv_path,
                    "git_commit": j.git_commit,
                    "config_hash": j.config_hash,
                    "started_at": j.started_at.isoformat() if j.started_at else None,
                    "finished_at": j.finished_at.isoformat() if j.finished_at else None,
                    "duration_seconds": dur,
                    "error_message": j.error_message,
                }
            )
        return out

    def trigger_training(
        self,
        *,
        scale: str = "yolov8s",
        epochs: int = 50,
        imgsz: int = 640,
        batch: int = 8,
        seed: int = 42,
        rect: bool = True,
        profile: str = "campus_lighting",
        precision: str = "auto",
        dataset_id: int | None = None,
        base_model_id: int | None = None,
        created_by: int | None = None,
        dry_run: bool = False,
        synchronous: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Acquire training mutex (`409` if busy) and launch hardware-safe YOLOv8 training."""
        import video_analytics.dashboard.services as services_pkg

        short_scale = _SCALE_TO_SHORT.get(scale)
        yolo_scale = _SCALE_TO_YOLO.get(scale)
        if short_scale is None or yolo_scale is None:
            raise ValueError(
                f"Unsupported YOLOv8 scale {scale!r}; expected n/s/m or yolov8n/s/m."
            )

        prec_mode = str(precision or "auto").strip().lower()
        if prec_mode not in VALID_PRECISION_MODES:
            raise ConfigValidationError(
                f"Unsupported precision mode {precision!r}; expected one of {sorted(VALID_PRECISION_MODES)}."
            )

        host_hw = detect_host_hardware()
        if prec_mode == "amp":
            eff_amp = True
            allow_tc_amp = bool(host_hw.supports_tensor_core_fp16)
        elif prec_mode == "fp32":
            eff_amp = False
            allow_tc_amp = False
        else:
            eff_amp = bool(host_hw.supports_tensor_core_fp16)
            allow_tc_amp = bool(host_hw.supports_tensor_core_fp16)

        host_device_name = (
            host_hw.gpu_name if host_hw.has_cuda else host_hw.cpu_short_name
        )

        if not self.ctx.training_lock.acquire(blocking=False):
            return (
                False,
                {
                    "status": "busy",
                    "error": f"A training job is already running on {host_device_name}.",
                },
            )

        script_path = resolve_train_script_path(self.ctx.repo_root)

        if dataset_id is None:
            try:
                build_train_kwargs(
                    scale=yolo_scale,
                    data_yaml="data/datasets/campus6/data.yaml",
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch),
                    seed=int(seed),
                    rect=bool(rect),
                    profile=profile,
                    amp=eff_amp,
                    half=False,
                    allow_tensor_core_amp=allow_tc_amp,
                    repo_root=self.ctx.repo_root,
                )
            except Exception:
                self.ctx.training_lock.release()
                raise

            # Note: zero `--database-url` in cli_args (`[REQ-010-09]`)
            cli_args = [
                "--scale",
                yolo_scale,
                "--epochs",
                str(int(epochs)),
                "--imgsz",
                str(int(imgsz)),
                "--batch",
                str(int(batch)),
                "--seed",
                str(int(seed)),
                "--rect" if rect else "--no-rect",
                "--profile",
                str(profile),
                "--precision",
                prec_mode,
                "--repo-root",
                str(self.ctx.repo_root),
            ]
            if dry_run:
                cli_args.append("--dry-run")

            with self.ctx.state_lock:
                self._training_state = {
                    "status": "running",
                    "job_id": None,
                    "run_dir": None,
                    "scale": yolo_scale,
                    "epochs": int(epochs),
                    "dry_run": bool(dry_run),
                    "updated_at": utcnow().isoformat(),
                    "error": None,
                }

            def _run_legacy_job() -> None:
                try:
                    invoke_train_script_in_process(
                        script_path, cli_args, self.ctx.database_url
                    )
                    with self.ctx.state_lock:
                        self._training_state = {
                            "status": "completed",
                            "job_id": None,
                            "run_dir": None,
                            "scale": yolo_scale,
                            "epochs": int(epochs),
                            "dry_run": bool(dry_run),
                            "updated_at": utcnow().isoformat(),
                            "error": None,
                        }
                except Exception as exc:
                    logger.error("Training job failed: %s", exc)
                    with self.ctx.state_lock:
                        self._training_state = {
                            "status": "failed",
                            "job_id": None,
                            "run_dir": None,
                            "scale": yolo_scale,
                            "epochs": int(epochs),
                            "dry_run": bool(dry_run),
                            "updated_at": utcnow().isoformat(),
                            "error": str(exc),
                        }
                finally:
                    self.ctx.training_lock.release()

            if synchronous:
                _run_legacy_job()
                with self.ctx.state_lock:
                    return True, dict(self._training_state)

            t = threading.Thread(
                target=_run_legacy_job, name="cva-train-worker", daemon=True
            )
            self._training_thread = t
            t.start()
            return (
                True,
                {
                    "status": "started",
                    "scale": yolo_scale,
                    "epochs": int(epochs),
                    "dry_run": bool(dry_run),
                },
            )

        try:
            with self.ctx.db_scope() as session:
                repo = AnalyticsRepository(session)
                active_id = repo.get_running_training_job_id()
                if active_id is not None:
                    self.ctx.training_lock.release()
                    return (
                        False,
                        {
                            "status": "busy",
                            "error": f"Training job {active_id} is already running on {host_device_name}.",
                        },
                    )
                ds = repo.get_active_dataset(int(dataset_id))
                if ds is None:
                    raise ValueError(f"dataset_id={dataset_id} not found")
                if ds.status != "frozen":
                    raise ValueError(
                        f"dataset_id={dataset_id} must be 'frozen' before training, got {ds.status!r}"
                    )
                rel_data_yaml = ds.data_yaml_path
                manifest_sha256 = ds.manifest_sha256

                build_train_kwargs(
                    scale=yolo_scale,
                    data_yaml=rel_data_yaml,
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch),
                    seed=int(seed),
                    rect=bool(rect),
                    profile=profile,
                    amp=eff_amp,
                    half=False,
                    allow_tensor_core_amp=allow_tc_amp,
                    repo_root=self.ctx.repo_root,
                )
                config_hash = compute_training_config_hash(
                    {
                        "scale": yolo_scale,
                        "data_yaml": rel_data_yaml,
                        "manifest_sha256": manifest_sha256,
                        "epochs": int(epochs),
                        "imgsz": int(imgsz),
                        "batch": int(batch),
                        "seed": int(seed),
                        "rect": bool(rect),
                        "amp": eff_amp,
                        "half": False,
                        "profile": profile,
                        "precision": prec_mode,
                    }
                )
                git_commit = resolve_git_commit(self.ctx.repo_root)
                repo = AnalyticsRepository(session)
                job = repo.create_training_job(
                    dataset_id=int(dataset_id),
                    base_model_id=base_model_id,
                    created_by=created_by,
                    scale=short_scale,
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch),
                    seed=int(seed),
                    rect=bool(rect),
                    amp=eff_amp,
                    allow_tensor_core_amp=allow_tc_amp,
                    half=False,
                    status="running",
                    run_dir=f"models/training/pending_{uuid.uuid4().hex[:12]}",
                    git_commit=git_commit,
                    config_hash=config_hash,
                )
                job.run_dir = f"models/training/job_{int(job.job_id)}"
                session.flush()
                job_id = int(job.job_id)
                run_dir = job.run_dir
        except Exception:
            if self.ctx.training_lock.locked():
                self.ctx.training_lock.release()
            raise

        run_root = self.ctx.repo_root / run_dir
        run_root.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(script_path),
            "--scale",
            yolo_scale,
            "--dataset-id",
            str(int(dataset_id)),
            "--job-id",
            str(job_id),
            "--epochs",
            str(int(epochs)),
            "--imgsz",
            str(int(imgsz)),
            "--batch",
            str(int(batch)),
            "--seed",
            str(int(seed)),
            "--rect" if rect else "--no-rect",
            "--run-dir",
            run_dir,
            "--git-commit",
            git_commit,
            "--profile",
            str(profile),
            "--precision",
            prec_mode,
            "--repo-root",
            str(self.ctx.repo_root),
        ]
        if dry_run:
            cmd.append("--dry-run")

        env = os.environ.copy()
        env["DATABASE_URL"] = self.ctx.database_url
        real_src_dir = str(get_repo_root() / "src")
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{real_src_dir}{os.pathsep}{existing_pp}" if existing_pp else real_src_dir
        )

        try:
            proc = services_pkg.subprocess.Popen(
                cmd,
                cwd=str(self.ctx.repo_root),
                env=env,
                stdout=services_pkg.subprocess.PIPE,
                stderr=services_pkg.subprocess.STDOUT,
                text=True,
            )
            self._training_proc = proc
            with self.ctx.db_scope() as session:
                AnalyticsRepository(session).set_training_job_pid(job_id, int(proc.pid))
        except Exception as exc:
            with self.ctx.db_scope() as session:
                AnalyticsRepository(session).fail_running_training_job(job_id, str(exc))
            self._training_proc = None
            self.ctx.training_lock.release()
            raise

        with self.ctx.state_lock:
            self._training_state = {
                "status": "running",
                "job_id": job_id,
                "run_dir": run_dir,
                "pid": int(proc.pid),
                "scale": yolo_scale,
                "epochs": int(epochs),
                "dry_run": bool(dry_run),
                "updated_at": utcnow().isoformat(),
                "error": None,
            }

        def _finalize_subprocess() -> None:
            rc = -1
            tail_chunks: list[str] = []
            tail_chars = 0
            log_file = run_root / "train.log"
            try:
                stream = getattr(proc, "stdout", None)
                if stream is not None and hasattr(stream, "readline"):
                    with log_file.open("w", encoding="utf-8", errors="replace") as log_fh:
                        for line in stream:
                            log_fh.write(line)
                            log_fh.flush()
                            tail_chunks.append(line)
                            tail_chars += len(line)
                            while tail_chars > 4096 and len(tail_chunks) > 1:
                                tail_chars -= len(tail_chunks.pop(0))
                    proc.wait()
                else:
                    stdout_data, _ = proc.communicate()
                    output_text = stdout_data or ""
                    try:
                        log_file.write_text(output_text, encoding="utf-8")
                    except OSError:
                        pass
                    tail_chunks = [output_text[-4096:]]

                rc = int(proc.returncode or 0)
                if job_id in self._cancelled_job_ids:
                    self._cancelled_job_ids.discard(job_id)
                    return

                joined_tail = "".join(tail_chunks).strip()
                err_tail = joined_tail[-1000:] if joined_tail else None
                with session_scope(self.ctx.session_factory) as worker_sess:
                    repo = AnalyticsRepository(worker_sess)
                    jr = repo.get_training_job(job_id)
                    if jr is not None and jr.status == "running":
                        if rc == 0:
                            repo.transition_training_job(
                                job_id,
                                status="completed",
                                results_csv_path=(
                                    f"{run_dir}/results.csv"
                                    if (run_root / "results.csv").is_file()
                                    else None
                                ),
                            )
                        else:
                            repo.transition_training_job(
                                job_id,
                                status="failed",
                                error_message=err_tail or f"train.py exited with code {rc}",
                            )

                with self.ctx.state_lock:
                    self._training_state = {
                        "status": "completed" if rc == 0 else "failed",
                        "job_id": job_id,
                        "run_dir": run_dir,
                        "pid": int(proc.pid),
                        "scale": yolo_scale,
                        "epochs": int(epochs),
                        "dry_run": bool(dry_run),
                        "updated_at": utcnow().isoformat(),
                        "error": None if rc == 0 else (err_tail or f"Exit code {rc}"),
                    }
            except Exception as exc:
                if job_id in self._cancelled_job_ids:
                    self._cancelled_job_ids.discard(job_id)
                    return
                logger.error("Subprocess training monitor error: %s", exc)
                with session_scope(self.ctx.session_factory) as worker_sess:
                    AnalyticsRepository(worker_sess).fail_running_training_job(
                        job_id, str(exc)
                    )
                with self.ctx.state_lock:
                    self._training_state = {
                        "status": "failed",
                        "job_id": job_id,
                        "run_dir": run_dir,
                        "scale": yolo_scale,
                        "epochs": int(epochs),
                        "dry_run": bool(dry_run),
                        "updated_at": utcnow().isoformat(),
                        "error": str(exc),
                    }
            finally:
                self._training_proc = None
                if self.ctx.training_lock.locked():
                    try:
                        self.ctx.training_lock.release()
                    except RuntimeError:
                        pass

        if synchronous:
            _finalize_subprocess()
            with self.ctx.state_lock:
                state = dict(self._training_state)
            return state["status"] == "completed", state

        t = threading.Thread(
            target=_finalize_subprocess, name="cva-train-worker", daemon=True
        )
        self._training_thread = t
        t.start()
        return (
            True,
            {
                "status": "started",
                "job_id": job_id,
                "run_dir": run_dir,
                "pid": int(proc.pid),
                "scale": yolo_scale,
                "epochs": int(epochs),
                "dry_run": bool(dry_run),
            },
        )

    def cancel_training_job(self, job_id: int) -> dict[str, Any]:
        """Delegate cancellation to `TrainingObservabilityService`."""
        return self.observability.cancel_job(self, job_id)

    def shutdown(self) -> None:
        """Stop active training subprocess and monitor thread cleanly."""
        proc = self._training_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        t_train = self._training_thread
        if t_train is not None and t_train.is_alive():
            t_train.join(timeout=2.0)


TrainingServiceMixin = TrainingService
