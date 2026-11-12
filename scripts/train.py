"""YOLOv8n/s/m FP32 fine-tuning trainer for Campus6 (`[REQ-CVA-09]`, Slide 28 E1).

Enforces NVIDIA GeForce GTX 1080 (Pascal GP104, 8 GB) hardware invariants:
  * `amp=False` and `half=False` (Pascal lacks Tensor Cores; FP16 runs at 1/64 FP32 speed)
  * Relative paths for `data.yaml` and saved `weights_path` in `model_versions`
  * `--dry-run` validation & DB registration without requiring GPU / CUDA wheels

Usage:
    python scripts/train.py --scale yolov8s --epochs 50 --dry-run
    python scripts/train.py --scale yolov8s --epochs 50 --batch 8 --device cuda:0
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import select

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from video_analytics.common.config import (  # noqa: E402
    ConfigValidationError,
    load_model_config,
)
from video_analytics.common.logging import configure_logging, get_logger  # noqa: E402
from video_analytics.storage.models import ModelVersion  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

logger = get_logger("scripts.train")

SUPPORTED_SCALES = frozenset({"yolov8n", "yolov8s", "yolov8m"})


def _to_repo_relative(path_val: str | Path, *, repo_root: Path) -> str:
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
    data_yaml: str | Path = "data/datasets/campus6/data.yaml",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 8,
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
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and construct Ultralytics `YOLO.train(...)` keyword arguments in FP32."""
    if amp is not False or half is not False:
        raise ConfigValidationError(
            "GTX 1080 Pascal GP104 requires FP32 training (amp=False and half=False)."
        )
    if scale not in SUPPORTED_SCALES:
        raise ConfigValidationError(
            f"Unsupported YOLOv8 scale {scale!r}; expected one of {sorted(SUPPORTED_SCALES)}."
        )
    if epochs <= 0:
        raise ConfigValidationError(f"epochs must be > 0, got {epochs}")
    if imgsz <= 0:
        raise ConfigValidationError(f"imgsz must be > 0, got {imgsz}")
    if batch <= 0:
        raise ConfigValidationError(f"batch must be > 0, got {batch}")
    if profile is not None and profile not in {"standard", "campus_lighting"}:
        raise ConfigValidationError(
            f"Unsupported training profile {profile!r}; expected 'standard' or 'campus_lighting'."
        )

    root = repo_root or REPO_ROOT
    rel_yaml = _to_repo_relative(data_yaml, repo_root=root)
    yaml_file = root / rel_yaml
    if not yaml_file.is_file():
        raise ConfigValidationError(f"Dataset YAML not found: {yaml_file}")

    run_name = name or f"{scale}_campus6_fp32"
    out: dict[str, Any] = {
        "data": str(yaml_file),
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "device": str(device),
        "amp": False,
        "half": False,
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


def register_trained_model(
    *,
    database_url: str | None,
    scale: str,
    version: str,
    weights_path: str,
    train_meta: dict[str, Any],
) -> int:
    """Upsert trained (or planned dry-run) detector entry in `model_versions`."""
    engine = build_engine(database_url)
    factory = build_session_factory(engine)
    try:
        with session_scope(factory) as session:
            row = session.scalar(
                select(ModelVersion).where(
                    ModelVersion.name == scale,
                    ModelVersion.version == version,
                )
            )
            if row is None:
                row = ModelVersion(
                    name=scale,
                    version=version,
                    kind="detector",
                    framework="ultralytics",
                    weights_path=weights_path,
                    config=train_meta,
                )
                session.add(row)
            else:
                row.kind = "detector"
                row.framework = "ultralytics"
                row.weights_path = weights_path
                row.config = train_meta
            session.flush()
            return int(row.model_id)
    finally:
        engine.dispose()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8n/s/m on Campus6 in FP32 (amp=False for GTX 1080)."
    )
    parser.add_argument(
        "--scale",
        choices=sorted(SUPPORTED_SCALES),
        default=None,
        help="YOLOv8 model scale (yolov8n, yolov8s, yolov8m).",
    )
    parser.add_argument(
        "--version",
        default="8.1-campus6-fp32",
        help="Version tag recorded in model_versions.",
    )
    parser.add_argument(
        "--data-yaml",
        default="data/datasets/campus6/data.yaml",
        help="Relative path to Campus6 data.yaml.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--profile",
        choices=["standard", "campus_lighting"],
        default="campus_lighting",
        help="Photometric training augmentation preset (default: campus_lighting).",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--weights-out",
        default=None,
        help="Relative destination path for exported best weights (default: models/weights/<scale>_campus6.pt).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate FP32 training plan and register ModelVersion without invoking GPU training.",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Optional SQLAlchemy database URL override.",
    )
    parser.add_argument(
        "--no-register-db",
        action="store_true",
        help="Skip registering trained ModelVersion in database.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional repository root override for isolated testing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    eff_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT

    base_cfg = load_model_config(eff_root / "configs" / "model.yaml")
    scale = args.scale or base_cfg.scale
    imgsz = args.imgsz or base_cfg.imgsz
    device = args.device or base_cfg.device
    rel_data_yaml = _to_repo_relative(args.data_yaml, repo_root=eff_root)
    rel_weights_out = _to_repo_relative(
        args.weights_out or f"models/weights/{scale}_campus6.pt",
        repo_root=eff_root,
    )

    kwargs = build_train_kwargs(
        scale=scale,
        data_yaml=rel_data_yaml,
        epochs=args.epochs,
        imgsz=imgsz,
        batch=args.batch,
        device=device,
        profile=args.profile,
        amp=False,
        half=False,
        repo_root=eff_root,
    )

    if not args.dry_run:
        from ultralytics import YOLO

        init_weights = eff_root / f"models/weights/{scale}.pt"
        start_ckpt = str(init_weights) if init_weights.is_file() else f"{scale}.pt"
        yolo_kwargs = {k: v for k, v in kwargs.items() if k != "half"}
        model = YOLO(start_ckpt)
        model.train(**yolo_kwargs)

        best_ckpt = Path(kwargs["project"]) / kwargs["name"] / "weights" / "best.pt"
        if best_ckpt.is_file():
            dst = eff_root / rel_weights_out
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_ckpt, dst)

    train_meta = {
        "scale": scale,
        "data_yaml": rel_data_yaml,
        "epochs": int(args.epochs),
        "imgsz": int(imgsz),
        "batch": int(args.batch),
        "device": str(device),
        "half": False,
        "amp": False,
        "dry_run": bool(args.dry_run),
    }

    if not args.no_register_db:
        model_id = register_trained_model(
            database_url=args.database_url,
            scale=scale,
            version=args.version,
            weights_path=rel_weights_out,
            train_meta=train_meta,
        )
        logger.info(
            "Registered detector ModelVersion id=%d (%s %s, FP32 amp=False, dry_run=%s)",
            model_id,
            scale,
            args.version,
            args.dry_run,
        )
    else:
        logger.info(
            "Validated FP32 training configuration (%s, epochs=%d, dry_run=%s)",
            scale,
            args.epochs,
            args.dry_run,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

