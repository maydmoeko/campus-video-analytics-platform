"""YAML configuration loader, environment interpolation, and GTX 1080 FP32 validation.

Loads `configs/{model,tracking,counting_lines,db}.yaml` with:
  * `${VAR:-default}` and `${VAR}` environment variable interpolation
  * Transparent `ENC(v1$...)` salted AES-256-GCM secret decryption
  * NVIDIA GeForce GTX 1080 (Pascal GP104) `FP32` guard (`half=False` enforced)
  * Campus 6-class taxonomy `{0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}`
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from video_analytics.common.security import decrypt_if_encrypted

EXPECTED_CAMPUS_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "bus",
    5: "truck",
}

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigValidationError(ValueError):
    """Raised when a YAML configuration file violates schema or hardware invariants."""


@dataclass(frozen=True)
class ModelConfig:
    """Validated YOLOv8 detector configuration (`configs/model.yaml`)."""

    scale: str
    weights_path: str
    imgsz: int
    conf_threshold: float
    iou_threshold: float
    device: str
    half: bool
    classes: dict[int, str]
    coco_class_map: dict[int, int]


@dataclass(frozen=True)
class TrackerConfig:
    """Validated ByteTrack multi-object tracker configuration (`configs/tracking.yaml`)."""

    tracker_type: str
    track_high_thresh: float
    track_low_thresh: float
    new_track_thresh: float
    track_buffer: int
    match_thresh: float
    fuse_score: bool


@dataclass(frozen=True)
class CountingLineSpec:
    """Single directional virtual counting line (`configs/counting_lines.yaml`)."""

    line_id: int | None
    name: str
    frame_width: int
    frame_height: int
    coordinates: tuple[tuple[int, int], tuple[int, int]]
    in_direction: str


@dataclass(frozen=True)
class CameraCountingConfig:
    """Camera metadata and its active virtual counting lines (`configs/counting_lines.yaml`)."""

    camera_name: str
    location: str | None
    source_type: str
    rtsp_url: str | None
    lines: tuple[CountingLineSpec, ...]


@dataclass(frozen=True)
class DatabaseConfig:
    """Database engine configuration (`configs/db.yaml`)."""

    url: str
    echo: bool
    pool_pre_ping: bool


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _is_relative_path(value: str) -> bool:
    return bool(value) and not value.startswith("/") and ":" not in value


def expand_env_value(raw: str) -> str:
    """Expand `${VAR:-default}` and `${VAR}` placeholders, decrypting `ENC(...)` values."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2) if match.group(2) is not None else ""
        env_val = os.environ.get(var_name)
        chosen = env_val if env_val not in (None, "") else default_val
        return decrypt_if_encrypted(chosen)

    expanded = _ENV_PLACEHOLDER_RE.sub(_replace, raw)
    return decrypt_if_encrypted(expanded)


def _expand_tree(node: Any) -> Any:
    if isinstance(node, str):
        return expand_env_value(node)
    if isinstance(node, list):
        return [_expand_tree(item) for item in node]
    if isinstance(node, dict):
        return {k: _expand_tree(v) for k, v in node.items()}
    return node


def load_yaml_config(
    path: str | Path,
    *,
    expand_env: bool = True,
) -> dict[str, Any]:
    """Load a YAML configuration file and optionally interpolate environment placeholders."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigValidationError(f"Configuration file not found: {cfg_path}")

    load_dotenv(_repo_root() / ".env", override=False)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigValidationError(f"Expected top-level mapping in {cfg_path}")

    return _expand_tree(data) if expand_env else data


def load_model_config(path: str | Path | None = None) -> ModelConfig:
    """Load and validate `configs/model.yaml`, enforcing GTX 1080 FP32 (`half=False`)."""
    cfg_path = Path(path) if path is not None else (_repo_root() / "configs" / "model.yaml")
    raw = load_yaml_config(cfg_path).get("model")
    if not isinstance(raw, dict):
        raise ConfigValidationError(f"Missing 'model' section in {cfg_path}")

    half = raw.get("half", False)
    if half is not False:
        raise ConfigValidationError(
            "GTX 1080 Pascal GP104 requires FP32 inference (set half: false in model.yaml)."
        )

    scale = str(raw.get("scale", "yolov8s")).strip()
    if scale not in {"yolov8n", "yolov8s", "yolov8m"}:
        raise ConfigValidationError(f"Unsupported YOLOv8 scale {scale!r}; expected yolov8n/s/m.")

    weights_path = str(raw.get("weights_path", f"models/weights/{scale}.pt")).strip()
    if not _is_relative_path(weights_path):
        raise ConfigValidationError(
            f"weights_path must be a repo-relative path, got {weights_path!r}."
        )

    imgsz = int(raw.get("imgsz", 640))
    conf_threshold = float(raw.get("conf_threshold", 0.25))
    iou_threshold = float(raw.get("iou_threshold", 0.45))
    if imgsz <= 0:
        raise ConfigValidationError(f"imgsz must be positive, got {imgsz}")
    if not (0.0 < conf_threshold <= 1.0):
        raise ConfigValidationError(f"conf_threshold must be in (0, 1], got {conf_threshold}")
    if not (0.0 < iou_threshold <= 1.0):
        raise ConfigValidationError(f"iou_threshold must be in (0, 1], got {iou_threshold}")

    raw_classes = raw.get("classes")
    if not isinstance(raw_classes, dict):
        raise ConfigValidationError("model.classes must define the 6 campus classes.")
    classes = {int(k): str(v) for k, v in raw_classes.items()}
    if classes != EXPECTED_CAMPUS_CLASSES:
        raise ConfigValidationError(
            f"model.classes must match {EXPECTED_CAMPUS_CLASSES}, got {classes}."
        )

    default_coco_map = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}
    raw_coco = raw.get("coco_class_map") or default_coco_map
    coco_class_map = {int(k): int(v) for k, v in raw_coco.items()}

    device = str(raw.get("device") or os.environ.get("YOLO_DEVICE", "cuda:0")).strip()
    return ModelConfig(
        scale=scale,
        weights_path=weights_path,
        imgsz=imgsz,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        device=device,
        half=False,
        classes=classes,
        coco_class_map=coco_class_map,
    )


def load_tracker_config(path: str | Path | None = None) -> TrackerConfig:
    """Load and validate `configs/tracking.yaml`."""
    cfg_path = Path(path) if path is not None else (_repo_root() / "configs" / "tracking.yaml")
    raw = load_yaml_config(cfg_path).get("tracker")
    if not isinstance(raw, dict):
        raise ConfigValidationError(f"Missing 'tracker' section in {cfg_path}")

    tracker_type = str(raw.get("tracker_type", "bytetrack")).strip().lower()
    if not tracker_type:
        raise ConfigValidationError("tracker.tracker_type must not be empty.")

    track_buffer = int(raw.get("track_buffer", 30))
    if track_buffer <= 0:
        raise ConfigValidationError(f"track_buffer must be > 0, got {track_buffer}")

    return TrackerConfig(
        tracker_type=tracker_type,
        track_high_thresh=float(raw.get("track_high_thresh", 0.5)),
        track_low_thresh=float(raw.get("track_low_thresh", 0.1)),
        new_track_thresh=float(raw.get("new_track_thresh", 0.6)),
        track_buffer=track_buffer,
        match_thresh=float(raw.get("match_thresh", 0.8)),
        fuse_score=bool(raw.get("fuse_score", True)),
    )


def load_counting_lines_config(
    path: str | Path | None = None,
) -> dict[str, CameraCountingConfig]:
    """Load and validate `configs/counting_lines.yaml` keyed by camera name."""
    cfg_path = (
        Path(path) if path is not None else (_repo_root() / "configs" / "counting_lines.yaml")
    )
    raw_cameras = load_yaml_config(cfg_path).get("cameras")
    if not isinstance(raw_cameras, dict) or not raw_cameras:
        raise ConfigValidationError(f"Missing or empty 'cameras' section in {cfg_path}")

    parsed: dict[str, CameraCountingConfig] = {}
    for cam_name, cam_data in raw_cameras.items():
        if not isinstance(cam_data, dict):
            raise ConfigValidationError(f"Camera {cam_name!r} entry must be a mapping.")

        source_type = str(cam_data.get("source_type", "file")).strip()
        if source_type not in {"file", "rtsp"}:
            raise ConfigValidationError(
                f"Camera {cam_name!r} has invalid source_type {source_type!r}."
            )

        lines_raw = cam_data.get("lines") or []
        line_specs: list[CountingLineSpec] = []
        for line_item in lines_raw:
            line_name = str(line_item.get("name", "")).strip()
            if not line_name:
                raise ConfigValidationError(f"Counting line on {cam_name!r} missing 'name'.")

            fw = int(line_item.get("frame_width", 0))
            fh = int(line_item.get("frame_height", 0))
            if fw <= 0 or fh <= 0:
                raise ConfigValidationError(
                    f"Counting line {line_name!r} requires positive frame_width/frame_height."
                )

            coords_raw = line_item.get("coordinates") or line_item.get("endpoints") or []
            if len(coords_raw) != 2:
                raise ConfigValidationError(
                    f"Counting line {line_name!r} must define exactly 2 coordinate points."
                )
            p1 = (int(coords_raw[0]["x"]), int(coords_raw[0]["y"]))
            p2 = (int(coords_raw[1]["x"]), int(coords_raw[1]["y"]))

            in_dir = str(line_item.get("in_direction", "")).strip()
            if in_dir not in {"positive", "negative"}:
                raise ConfigValidationError(
                    f"Counting line {line_name!r} invalid in_direction={in_dir!r}; "
                    "expected 'positive' or 'negative'."
                )

            raw_id = line_item.get("line_id")
            line_specs.append(
                CountingLineSpec(
                    line_id=int(raw_id) if raw_id is not None else None,
                    name=line_name,
                    frame_width=fw,
                    frame_height=fh,
                    coordinates=(p1, p2),
                    in_direction=in_dir,
                )
            )

        parsed[str(cam_name)] = CameraCountingConfig(
            camera_name=str(cam_name),
            location=cam_data.get("location"),
            source_type=source_type,
            rtsp_url=cam_data.get("rtsp_url"),
            lines=tuple(line_specs),
        )

    return parsed


def load_db_config(
    path: str | Path | None = None,
    *,
    expand_env: bool = True,
) -> DatabaseConfig:
    """Load `configs/db.yaml`."""
    cfg_path = Path(path) if path is not None else (_repo_root() / "configs" / "db.yaml")
    raw = load_yaml_config(cfg_path, expand_env=expand_env).get("database")
    if not isinstance(raw, dict):
        raise ConfigValidationError(f"Missing 'database' section in {cfg_path}")

    url = str(raw.get("url", "")).strip()
    if not url:
        raise ConfigValidationError(f"database.url must not be empty in {cfg_path}")

    return DatabaseConfig(
        url=url,
        echo=bool(raw.get("echo", False)),
        pool_pre_ping=bool(raw.get("pool_pre_ping", True)),
    )

