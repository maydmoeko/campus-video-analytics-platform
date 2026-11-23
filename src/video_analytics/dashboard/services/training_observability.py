"""Training job observability, path-confined curve/log reads, and safe cancellation mixin."""

from __future__ import annotations

from collections import deque
import csv
import os
import signal
from pathlib import Path
from typing import Any

from video_analytics.common.config import ConfigValidationError
from video_analytics.common.logging import get_logger
from video_analytics.common.process_lock import is_pid_running as _is_pid_running
from video_analytics.storage.models import TrainingJob, utcnow
from video_analytics.storage.session import session_scope

logger = get_logger("dashboard.services.training_observability")

_MAX_LOG_TAIL_LINES = 400
_MAX_LOG_TAIL_BYTES = 512 * 1024  # 512 KB bounded read from EOF


class TrainingObservabilityMixin:
    """Path-confined curves/logs, lightweight runtime state, and safe subprocess cancellation."""

    def _resolve_confined_training_file(self, rel_path: str) -> Path:
        """Resolve `rel_path` strictly within `<repo_root>/models/training/` (`[REQ-009-05]`)."""
        raw = str(rel_path or "").strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ":" in raw:
            raise ConfigValidationError(
                f"Training artifact path must be relative inside models/training: {rel_path!r}"
            )
        allowed_root = (self.repo_root / "models" / "training").resolve()
        candidate = (self.repo_root / raw).resolve()
        try:
            candidate.relative_to(allowed_root)
        except ValueError as exc:
            raise ConfigValidationError(
                f"Training artifact path escapes models/training directory: {rel_path!r}"
            ) from exc
        return candidate

    def get_training_state(self) -> dict[str, Any]:
        """Return thread-safe snapshot of in-memory training status with zero DB queries."""
        with self._state_lock:
            return dict(self._training_state)

    def get_training_curves(self, job_id: int) -> dict[str, Any]:
        """Parse Ultralytics `results.csv` into loss & mAP epoch curves for `job_id`."""
        with session_scope(self.session_factory) as session:
            job = session.get(TrainingJob, int(job_id))
            if job is None:
                raise ValueError(f"TrainingJob job_id={job_id} not found.")
            status = job.status
            run_dir = job.run_dir
            csv_rel = job.results_csv_path or f"{run_dir}/results.csv"

        csv_path = self._resolve_confined_training_file(csv_rel)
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

    def get_training_log(self, job_id: int, *, tail: int = 200) -> dict[str, Any]:
        """Return bounded trailing lines (`<= 400`) from `models/training/job_<id>/train.log`."""
        bounded_tail = max(1, min(int(tail), _MAX_LOG_TAIL_LINES))
        with session_scope(self.session_factory) as session:
            job = session.get(TrainingJob, int(job_id))
            if job is None:
                raise ValueError(f"TrainingJob job_id={job_id} not found.")
            status = job.status
            run_dir = job.run_dir
            err_msg = job.error_message

        log_rel = f"{run_dir}/train.log"
        log_path = self._resolve_confined_training_file(log_rel)
        exists = log_path.is_file()
        lines: list[str] = []
        if exists:
            size = log_path.stat().st_size
            with log_path.open("rb") as fh:
                if size > _MAX_LOG_TAIL_BYTES:
                    fh.seek(size - _MAX_LOG_TAIL_BYTES)
                    fh.readline()  # discard partial leading line
                raw_text = fh.read().decode("utf-8", errors="replace")
            ring: deque[str] = deque(raw_text.splitlines(), maxlen=bounded_tail)
            lines = list(ring)

        return {
            "job_id": int(job_id),
            "status": status,
            "log_path": log_rel,
            "exists": exists,
            "total_lines_returned": len(lines),
            "lines": lines,
            "text": "\n".join(lines),
            "error_message": err_msg,
        }

    def cancel_training_job(self, job_id: int) -> dict[str, Any]:
        """Terminate an active running training job cleanly and release the GPU mutex."""
        target_id = int(job_id)
        with session_scope(self.session_factory) as session:
            job = session.get(TrainingJob, target_id)
            if job is None:
                raise ValueError(f"TrainingJob job_id={target_id} not found.")
            if job.status != "running":
                raise RuntimeError(
                    f"TrainingJob job_id={target_id} is not running (status={job.status!r})."
                )
            job_pid = job.pid

        self._cancelled_job_ids.add(target_id)
        proc = self._training_proc
        terminated = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
                terminated = True
            except Exception:
                try:
                    proc.kill()
                    terminated = True
                except Exception:
                    pass
        elif job_pid and int(job_pid) != os.getpid() and _is_pid_running(int(job_pid)):
            try:
                os.kill(int(job_pid), signal.SIGTERM)
                terminated = True
            except OSError:
                pass

        now = utcnow()
        with session_scope(self.session_factory) as session:
            job = session.get(TrainingJob, target_id)
            if job is not None and job.status == "running":
                job.status = "cancelled"
                job.error_message = "Cancelled by Admin."
                job.finished_at = now

        self._training_proc = None
        if self.training_lock.locked():
            try:
                self.training_lock.release()
            except RuntimeError:
                pass

        with self._state_lock:
            self._training_state = {
                **self._training_state,
                "status": "cancelled",
                "job_id": target_id,
                "updated_at": now.isoformat(),
                "error": "Cancelled by Admin.",
            }
            state_copy = dict(self._training_state)

        logger.info(
            "Cancelled training job_id=%d (pid=%s, terminated=%s)",
            target_id,
            job_pid,
            terminated,
        )
        return {
            "job_id": target_id,
            "status": "cancelled",
            "terminated": terminated,
            "training_state": state_copy,
        }
