"""Safe DB Maintenance Utility to Inspect & Purge Invalid Evaluation Runs (`[REQ-018-02]`, `[REQ-018.1-08]`).

Identifies objectively invalid `EvaluationRun` rows polluted by pre-SPEC-018 bugs:
  1. Hardware OS/GPU mismatch (e.g., `Darwin` macOS stamped with `NVIDIA` / `GTX` / `RTX` GPU).
  2. Empty-GT `1.0` metric inflation (`confusion_matrix_json` sum == 0 while `map_50 >= 0.999` or `precision >= 0.999`).

Routes 100% of database queries and deletes through `AnalyticsRepository` (`ADR-0005`).
Defaults to `--dry-run` (read-only). Pass `--apply` explicitly to delete flagged runs and
orphaned invalid `HardwareConfig` rows inside a single DB transaction.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from video_analytics.storage.models import EvaluationRun, HardwareConfig
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    resolve_database_url,
    session_scope,
)

_NVIDIA_TOKENS = ("nvidia", "gtx", "rtx", "quadro", "tesla", "pascal")


def _is_mismatched_hardware(hw: HardwareConfig | None) -> bool:
    if hw is None:
        return False
    os_str = str(hw.os or "").strip().lower()
    gpu_str = str(hw.gpu or "").strip().lower()
    if os_str.startswith("darwin") and any(tok in gpu_str for tok in _NVIDIA_TOKENS):
        return True
    return False


def _is_empty_gt_inflated(run: EvaluationRun) -> bool:
    cm_json = run.confusion_matrix_json
    if not isinstance(cm_json, dict):
        return False
    matrix = cm_json.get("matrix")
    if not isinstance(matrix, list) or not matrix:
        return False
    total = 0
    for row in matrix:
        if isinstance(row, list):
            for cell in row:
                try:
                    total += int(cell)
                except (TypeError, ValueError):
                    pass
    if total != 0:
        return False
    return bool(
        (run.map_50 is not None and float(run.map_50) >= 0.999)
        or (run.precision is not None and float(run.precision) >= 0.999)
    )


def find_invalid_evaluation_runs(session: Session) -> list[dict[str, Any]]:
    """Return metadata for all invalid `EvaluationRun` rows via `AnalyticsRepository` (`ADR-0005`)."""
    repo = AnalyticsRepository(session)
    hw_map = {int(h.config_id): h for h in repo.list_all_hardware_configs()}
    flagged: list[dict[str, Any]] = []
    for run in repo.list_all_evaluation_runs_ascending():
        hw = hw_map.get(int(run.config_id)) if run.config_id is not None else None
        reasons: list[str] = []
        if _is_mismatched_hardware(hw):
            reasons.append(f"os_gpu_mismatch({hw.os!r} vs {hw.gpu!r})")
        if _is_empty_gt_inflated(run):
            reasons.append("empty_gt_inflated_1.0")
        if reasons:
            flagged.append(
                {
                    "run_id": int(run.run_id),
                    "experiment_code": str(run.experiment_code),
                    "config_id": int(run.config_id) if run.config_id is not None else None,
                    "map_50": run.map_50,
                    "gpu": hw.gpu if hw is not None else None,
                    "os": hw.os if hw is not None else None,
                    "reasons": reasons,
                }
            )
    return flagged


def purge_invalid_evaluation_runs(
    session_factory: sessionmaker[Session], *, apply: bool = False
) -> dict[str, Any]:
    """Dry-run or apply cleanup of invalid evaluation runs and orphaned bogus hardware configs."""
    with session_scope(session_factory) as session:
        repo = AnalyticsRepository(session)
        candidates = find_invalid_evaluation_runs(session)
        cand_run_ids = [c["run_id"] for c in candidates]
        cand_hw_ids = sorted(
            {c["config_id"] for c in candidates if c["config_id"] is not None}
        )
        deleted_runs = 0
        deleted_hw = 0

        if apply and cand_run_ids:
            deleted_runs = repo.delete_evaluation_runs_cascade(cand_run_ids)
            deleted_hw = repo.delete_unused_hardware_configs(
                cand_hw_ids, predicate=_is_mismatched_hardware
            )

        return {
            "apply": bool(apply),
            "candidate_count": len(candidates),
            "candidate_run_ids": cand_run_ids,
            "candidates": candidates,
            "deleted_runs": deleted_runs,
            "deleted_hardware_configs": deleted_hw,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect and optionally purge invalid pre-SPEC-018 evaluation runs."
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="Optional SQLAlchemy database URL (defaults to active .env DATABASE_URL).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply deletion (default without --apply is read-only --dry-run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Explicitly run in read-only dry-run mode (default).",
    )
    args = parser.parse_args(argv)
    db_url = args.db_url or resolve_database_url()
    engine = build_engine(db_url)
    try:
        factory = build_session_factory(engine)
        result = purge_invalid_evaluation_runs(
            factory, apply=bool(args.apply and not args.dry_run)
        )
        print(json.dumps(result, indent=2))
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
