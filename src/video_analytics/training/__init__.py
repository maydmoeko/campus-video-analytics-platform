"""Training configuration builder, reproducibility hashing, and model registration package."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from video_analytics.common.config import ConfigValidationError
from video_analytics.common.paths import ProjectPaths, get_repo_root
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

SUPPORTED_SCALES = frozenset({"yolov8n", "yolov8s", "yolov8m"})
SHORT_TO_YOLO_SCALE = {
    "n": "yolov8n",
    "s": "yolov8s",
    "m": "yolov8m",
    "yolov8n": "yolov8n",
    "yolov8s": "yolov8s",
    "yolov8m": "yolov8m",
}


def _default_repo_root() -> Path:
    return get_repo_root()


def to_repo_relative(path_val: str | Path, *, repo_root: Path) -> str:
    """Normalize `path_val` to a POSIX relative path strictly inside `repo_root`."""
    raw = str(path_val).strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    if raw and not raw.startswith("/") and ":" not in raw:
        return raw
    resolved = Path(path_val).resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError as exc:
        raise ConfigValidationError(
            f"Path must reside inside repository root for portable DB storage: {path_val}"
        ) from exc


def build_train_kwargs(
    *,
    scale: str = "yolov8s",
    data_yaml: str | Path | None = None,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 8,
    seed: int = 42,
    rect: bool = True,
    device: str = "cuda:0",
    project: str = "models/runs",
    name: str | None = None,
    profile: str | None = None,
    hsv_h: float | None = None,
    hsv_s: float | None = None,
    hsv_v: float | None = None,
    erasing: float | None = None,
    mosaic: float | None = None,
    fliplr: float | None = None,
    amp: bool = False,
    half: bool = False,
    allow_tensor_core_amp: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and construct Ultralytics `YOLO.train(...)` keyword arguments.

    Enforces FP32 (`amp=False`, `half=False`) on Pascal GTX 1080 / CPU hosts while
    unlocking Tensor-Core `amp=True` when `allow_tensor_core_amp=True` on CC >= 7.0 GPUs.
    """
    if half is not False or (amp is not False and not allow_tensor_core_amp):
        raise ConfigValidationError(
            "GTX 1080 Pascal GP104 requires FP32 training (amp=False and half=False)."
        )
    if scale not in SUPPORTED_SCALES:
        raise ConfigValidationError(
            f"Unsupported YOLOv8 scale {scale!r}; expected one of {sorted(SUPPORTED_SCALES)}."
        )
    if epochs <= 0:
        raise ConfigValidationError(f"epochs must be > 0, got {epochs}")
    if imgsz < 320:
        raise ConfigValidationError(f"imgsz must be >= 320, got {imgsz}")
    if batch <= 0:
        raise ConfigValidationError(f"batch must be > 0, got {batch}")
    if profile is not None and profile not in {"standard", "campus_lighting", "all_weather"}:
        raise ConfigValidationError(
            f"Unsupported training profile {profile!r}; expected 'standard', 'campus_lighting', or 'all_weather'."
        )

    root = repo_root or _default_repo_root()
    effective_data_yaml = (
        data_yaml if data_yaml is not None else ProjectPaths(root).dataset_yaml_rel
    )
    rel_yaml = to_repo_relative(effective_data_yaml, repo_root=root)
    yaml_file = root / rel_yaml
    if not yaml_file.is_file():
        raise ConfigValidationError(f"Dataset YAML not found: {yaml_file}")

    run_name = name or f"{scale}_campus6_{'amp' if amp else 'fp32'}"
    out: dict[str, Any] = {
        "data": str(yaml_file),
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "seed": int(seed),
        "rect": bool(rect),
        "device": str(device),
        "amp": bool(amp),
        "half": bool(half),
        "project": str(root / project),
        "name": run_name,
        "exist_ok": True,
    }
    if profile == "campus_lighting":
        out.update(
            {
                "hsv_h": 0.015,
                "hsv_s": 0.65,
                "hsv_v": 0.45,
                "erasing": 0.25,
                "mosaic": 1.0,
                "fliplr": 0.5,
            }
        )
    elif profile == "all_weather":
        out.update(
            {
                "hsv_h": 0.02,
                "hsv_s": 0.75,
                "hsv_v": 0.55,
                "erasing": 0.35,
                "mosaic": 1.0,
                "fliplr": 0.5,
            }
        )
    for aug_key, aug_val in (
        ("hsv_h", hsv_h),
        ("hsv_s", hsv_s),
        ("hsv_v", hsv_v),
        ("erasing", erasing),
        ("mosaic", mosaic),
        ("fliplr", fliplr),
    ):
        if aug_val is not None:
            out[aug_key] = float(aug_val)
    return out


def sha256_file_if_exists(path: Path) -> str | None:
    """Compute streaming SHA-256 hex digest if `path` exists."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_git_commit(repo_root: Path) -> str:
    """Return short Git HEAD hash or `unknown` if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8", errors="ignore").strip() or "unknown"
    except Exception:
        return "unknown"


def compute_training_config_hash(payload: dict[str, Any]) -> str:
    """Return deterministic SHA-256 hex digest of sorted JSON training parameters."""
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_dry_run_results_csv(csv_path: Path, epochs: int) -> None:
    """Write deterministic synthetic Ultralytics-format epoch metrics for `--dry-run` tests."""
    lines = ["epoch,train/box_loss,metrics/mAP50(B),metrics/mAP50-95(B)"]
    for ep in range(1, max(1, int(epochs)) + 1):
        loss = max(0.05, 1.2 - 0.15 * ep)
        map50 = min(0.95, 0.35 + 0.08 * ep)
        map50_95 = min(0.75, 0.20 + 0.05 * ep)
        lines.append(f"{ep},{loss:.4f},{map50:.4f},{map50_95:.4f}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def register_trained_model(
    *,
    database_url: str | None,
    scale: str,
    version: str,
    weights_path: str,
    train_meta: dict[str, Any],
    dataset_id: int | None = None,
    training_job_id: int | None = None,
    parent_model_id: int | None = None,
    weights_sha256: str | None = None,
    create_new_version: bool = False,
) -> int:
    """Register trained ModelVersion row (`candidate` when linked to a TrainingJob)."""
    engine = build_engine(database_url)
    factory = build_session_factory(engine)
    try:
        with session_scope(factory) as session:
            row = AnalyticsRepository(session).upsert_trained_model_version(
                scale=scale,
                version=version,
                weights_path=weights_path,
                train_meta=train_meta,
                dataset_id=dataset_id,
                training_job_id=training_job_id,
                parent_model_id=parent_model_id,
                weights_sha256=weights_sha256,
                create_new_version=create_new_version,
            )
            return int(row.model_id)
    finally:
        engine.dispose()


def resolve_train_script_path(repo_root: Path) -> Path:
    """Resolve `scripts/train.py` inside `repo_root` or installed repository root."""
    candidate = repo_root / "scripts" / "train.py"
    if candidate.is_file():
        return candidate
    return _default_repo_root() / "scripts" / "train.py"


def invoke_train_script_in_process(
    script_path: Path, cli_args: list[str], database_url: str
) -> int:
    """Invoke `scripts/train.py:main` without `sys.path` hacks or exposing `DATABASE_URL` in argv."""
    spec = importlib.util.spec_from_file_location("_cva_train_runner", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load training entrypoint: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prev_db = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = database_url
    try:
        return int(mod.main(cli_args))
    finally:
        if prev_db is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev_db


__all__ = [
    "SHORT_TO_YOLO_SCALE",
    "SUPPORTED_SCALES",
    "build_train_kwargs",
    "compute_training_config_hash",
    "invoke_train_script_in_process",
    "register_trained_model",
    "resolve_git_commit",
    "resolve_train_script_path",
    "sha256_file_if_exists",
    "to_repo_relative",
    "write_dry_run_results_csv",
]
