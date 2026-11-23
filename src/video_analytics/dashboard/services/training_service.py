"""YOLOv8 FP32 training job orchestration, orphan recovery, and 4-slot routing service mixin."""

from __future__ import annotations

import csv
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select

from video_analytics.common.logging import get_logger
from video_analytics.common.process_lock import is_pid_running as _is_pid_running
from video_analytics.storage.models import Dataset, TrainingJob, utcnow
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import session_scope

logger = get_logger("dashboard.services.training")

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


class TrainingServiceMixin:
    """Service methods for GTX 1080 FP32 training job scheduling & loss curves."""

    def recover_orphaned_training_jobs(self) -> list[int]:
        """Mark stale `running` TrainingJobs whose OS PID is dead as `failed` on startup."""
        recovered: list[int] = []
        with session_scope(self.session_factory) as session:
            running_jobs = session.scalars(
                select(TrainingJob).where(TrainingJob.status == "running")
            ).all()
            repo = AnalyticsRepository(session)
            for job in running_jobs:
                if not _is_pid_running(job.pid):
                    repo.transition_training_job(
                        int(job.job_id),
                        status="failed",
                        error_message=(
                            f"Orphaned training job (pid={job.pid}) recovered as failed on startup."
                        ),
                    )
                    recovered.append(int(job.job_id))
        if recovered:
            logger.warning("Recovered orphaned training jobs on startup: %s", recovered)
        return recovered

    def list_training_jobs(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """Return recent Domain 3 `TrainingJob` records for Models -> Training UI."""
        with session_scope(self.session_factory) as session:
            jobs = session.scalars(
                select(TrainingJob).order_by(TrainingJob.job_id.desc()).limit(limit)
            ).all()
            return [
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
                    "status": j.status,
                    "pid": j.pid,
                    "run_dir": j.run_dir,
                    "results_csv_path": j.results_csv_path,
                    "git_commit": j.git_commit,
                    "config_hash": j.config_hash,
                    "started_at": j.started_at.isoformat() if j.started_at else None,
                    "finished_at": j.finished_at.isoformat() if j.finished_at else None,
                    "error_message": j.error_message,
                }
                for j in jobs
            ]

    def get_training_curves(self, job_id: int) -> dict[str, Any]:
        """Parse Ultralytics `results.csv` into loss & mAP epoch curves for `job_id`."""
        with session_scope(self.session_factory) as session:
            job = session.get(TrainingJob, int(job_id))
            if job is None:
                raise ValueError(f"TrainingJob job_id={job_id} not found.")
            status = job.status
            run_dir = job.run_dir
            csv_rel = job.results_csv_path or f"{run_dir}/results.csv"

        csv_path = (self.repo_root / csv_rel).resolve()
        epochs_list: list[int] = []
        box_loss_list: list[float] = []
        cls_loss_list: list[float] = []
        dfl_loss_list: list[float] = []
        map50_list: list[float] = []
        map50_95_list: list[float] = []
        precision_list: list[float] = []
        recall_list: list[float] = []

        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    cleaned = {
                        str(k).strip(): str(v).strip()
                        for k, v in row.items()
                        if k is not None and v is not None
                    }
                    if not cleaned.get("epoch"):
                        continue
                    try:
                        epochs_list.append(int(float(cleaned["epoch"])))
                    except ValueError:
                        continue
                    for key, target in (
                        ("train/box_loss", box_loss_list),
                        ("train/cls_loss", cls_loss_list),
                        ("train/dfl_loss", dfl_loss_list),
                        ("metrics/mAP50(B)", map50_list),
                        ("metrics/mAP50-95(B)", map50_95_list),
                        ("metrics/precision(B)", precision_list),
                        ("metrics/recall(B)", recall_list),
                    ):
                        if key in cleaned and cleaned[key] != "":
                            try:
                                target.append(float(cleaned[key]))
                            except ValueError:
                                pass

        return {
            "job_id": int(job_id),
            "status": status,
            "run_dir": run_dir,
            "results_csv_path": csv_rel,
            "epochs": epochs_list,
            "box_loss": box_loss_list,
            "cls_loss": cls_loss_list,
            "dfl_loss": dfl_loss_list,
            "map50": map50_list,
            "map50_95": map50_95_list,
            "precision": precision_list,
            "recall": recall_list,
        }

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
        dataset_id: int | None = None,
        base_model_id: int | None = None,
        created_by: int | None = None,
        dry_run: bool = False,
        synchronous: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Acquire GTX 1080 GPU mutex (`409` if busy) and launch isolated `FP32` (`amp=False`) training."""
        import train as train_cli
        import video_analytics.dashboard.services as services_pkg

        short_scale = _SCALE_TO_SHORT.get(scale)
        yolo_scale = _SCALE_TO_YOLO.get(scale)
        if short_scale is None or yolo_scale is None:
            raise ValueError(f"Unsupported YOLOv8 scale {scale!r}; expected n/s/m or yolov8n/s/m.")

        if not self.training_lock.acquire(blocking=False):
            return (
                False,
                {
                    "status": "busy",
                    "error": "A GPU training job is already running on GTX 1080.",
                },
            )

        if dataset_id is None:
            try:
                train_cli.build_train_kwargs(
                    scale=yolo_scale,
                    data_yaml="data/datasets/campus6/data.yaml",
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch),
                    seed=int(seed),
                    rect=bool(rect),
                    profile=profile,
                    amp=False,
                    half=False,
                    repo_root=self.repo_root,
                )
            except Exception:
                self.training_lock.release()
                raise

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
                "--repo-root",
                str(self.repo_root),
                "--database-url",
                self.database_url,
            ]
            if dry_run:
                cli_args.append("--dry-run")

            with self._state_lock:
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
                    train_cli.main(cli_args)
                    with self._state_lock:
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
                    with self._state_lock:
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
                    self.training_lock.release()

            if synchronous:
                _run_legacy_job()
                with self._state_lock:
                    return True, dict(self._training_state)

            t = threading.Thread(target=_run_legacy_job, name="cva-train-worker", daemon=True)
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
            with session_scope(self.session_factory) as session:
                active_id = session.scalar(
                    select(TrainingJob.job_id).where(TrainingJob.status == "running")
                )
                if active_id is not None:
                    self.training_lock.release()
                    return (
                        False,
                        {
                            "status": "busy",
                            "error": f"Training job {active_id} is already running on GTX 1080.",
                        },
                    )
                ds = session.get(Dataset, int(dataset_id))
                if ds is None or ds.deleted_at is not None:
                    raise ValueError(f"dataset_id={dataset_id} not found")
                if ds.status != "frozen":
                    raise ValueError(
                        f"dataset_id={dataset_id} must be 'frozen' before training, got {ds.status!r}"
                    )
                rel_data_yaml = ds.data_yaml_path
                manifest_sha256 = ds.manifest_sha256

                train_cli.build_train_kwargs(
                    scale=yolo_scale,
                    data_yaml=rel_data_yaml,
                    epochs=int(epochs),
                    imgsz=int(imgsz),
                    batch=int(batch),
                    seed=int(seed),
                    rect=bool(rect),
                    profile=profile,
                    amp=False,
                    half=False,
                    repo_root=self.repo_root,
                )
                config_hash = train_cli.compute_training_config_hash(
                    {
                        "scale": yolo_scale,
                        "data_yaml": rel_data_yaml,
                        "manifest_sha256": manifest_sha256,
                        "epochs": int(epochs),
                        "imgsz": int(imgsz),
                        "batch": int(batch),
                        "seed": int(seed),
                        "rect": bool(rect),
                        "amp": False,
                        "half": False,
                        "profile": profile,
                    }
                )
                git_commit = train_cli.resolve_git_commit(self.repo_root)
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
                    amp=False,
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
            if self.training_lock.locked():
                self.training_lock.release()
            raise

        run_root = self.repo_root / run_dir
        run_root.mkdir(parents=True, exist_ok=True)
        script_path = self.repo_root / "scripts" / "train.py"
        if not script_path.is_file():
            script_path = Path(__file__).resolve().parents[4] / "scripts" / "train.py"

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
            "--repo-root",
            str(self.repo_root),
        ]
        if dry_run:
            cmd.append("--dry-run")

        env = os.environ.copy()
        env["DATABASE_URL"] = self.database_url
        real_src_dir = str(Path(__file__).resolve().parents[4] / "src")
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{real_src_dir}{os.pathsep}{existing_pp}" if existing_pp else real_src_dir
        )

        try:
            proc = services_pkg.subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=env,
                stdout=services_pkg.subprocess.PIPE,
                stderr=services_pkg.subprocess.STDOUT,
                text=True,
            )
            self._training_proc = proc
            with session_scope(self.session_factory) as session:
                jr = session.get(TrainingJob, job_id)
                if jr is not None:
                    jr.pid = int(proc.pid)
        except Exception as exc:
            with session_scope(self.session_factory) as session:
                jr = session.get(TrainingJob, job_id)
                if jr is not None and jr.status == "running":
                    jr.status = "failed"
                    jr.error_message = str(exc)
                    jr.finished_at = utcnow()
            self._training_proc = None
            self.training_lock.release()
            raise

        with self._state_lock:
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
            output_text = ""
            try:
                stdout_data, _ = proc.communicate()
                output_text = stdout_data or ""
                rc = int(proc.returncode or 0)
                try:
                    (run_root / "train.log").write_text(output_text, encoding="utf-8")
                except OSError:
                    pass

                err_tail = output_text.strip()[-1000:] if output_text.strip() else None
                with session_scope(self.session_factory) as session:
                    repo = AnalyticsRepository(session)
                    jr = session.get(TrainingJob, job_id)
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

                with self._state_lock:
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
                logger.error("Subprocess training monitor error: %s", exc)
                with session_scope(self.session_factory) as session:
                    jr = session.get(TrainingJob, job_id)
                    if jr is not None and jr.status == "running":
                        jr.status = "failed"
                        jr.error_message = str(exc)
                        jr.finished_at = utcnow()
                with self._state_lock:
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
                if self.training_lock.locked():
                    self.training_lock.release()

        if synchronous:
            _finalize_subprocess()
            with self._state_lock:
                state = dict(self._training_state)
            return state["status"] == "completed", state

        t = threading.Thread(target=_finalize_subprocess, name="cva-train-worker", daemon=True)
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

