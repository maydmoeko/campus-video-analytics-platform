"""YAML configuration loader, environment interpolation, and GTX 1080 FP32 validation.

Loads `configs/{model,tracking,counting_lines,db,lifecycle}.yaml` with:
  * `${VAR:-default}` and `${VAR}` environment variable interpolation
  * Transparent `ENC(v1$...)` salted AES-256-GCM secret decryption
  * NVIDIA GeForce GTX 1080 (Pascal GP104) `FP32` guard (`half=False`, `amp=False` enforced)
  * Campus 6-class taxonomy `{0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}`
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import importlib.metadata
import os
from pathlib import Path
import platform
import re
from typing import Any

import yaml

from video_analytics.common.paths import (
    get_repo_root,
    lifecycle_override_path,
    read_dotenv_values,
    resolve_config_workspace_root,
)
from video_analytics.common.security import decrypt_if_encrypted

EXPECTED_CAMPUS_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "bus",
    5: "truck",
}
VALID_YOLO_SCALES: frozenset[str] = frozenset({"yolov8n", "yolov8s", "yolov8m"})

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
    lost_hold_seconds: float = 1.2
    min_track_frames: int = 2


@dataclass(frozen=True)
class CountingLineSpec:
    """Single directional virtual counting line (`configs/counting_lines.yaml`)."""

    line_id: int | None
    name: str
    frame_width: int
    frame_height: int
    coordinates: tuple[tuple[int, int], tuple[int, int]]
    in_direction: str
    anchor_mode: str = "centroid"
    hysteresis_px: float = 0.0
    confirm_frames: int = 1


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


@dataclass(frozen=True)
class ModelRoutingConfig:
    """4-slot YOLOv8 sub-variant and checkpoint assignment (`[REQ-CVA-20]`)."""

    pre_annotation_model: str = "yolov8m"
    training_base_scale: str = "yolov8s"
    evaluation_candidate_model_id: int | None = None
    active_live_detector_model_id: int | None = None


@dataclass(frozen=True)
class FPSProfileConfig:
    """Camera FPS sampling, ByteTrack hold duration, and live ring-buffer pacing (`[REQ-CVA-18]`)."""

    native_fps: float = 25.0
    sample_fps: float = 2.0
    lost_hold_seconds: float = 1.2
    drop_frames_when_behind: bool = True
    min_track_frames: int = 2


@dataclass(frozen=True)
class PhotometricConfig:
    """Low-light `LAB-CLAHE` pre-conditioning and active gate ROI / shadow filter (`[REQ-CVA-19]`)."""

    enable_low_light_clahe: bool = True
    clahe_luma_threshold: float = 65.0
    clahe_clip_limit: float = 2.0
    enable_weather_dehaze: bool = False
    min_box_area_px: float = 36.0
    max_aspect_ratio: float = 6.5
    roi_polygon_normalized: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class PromotionGateConfig:
    """Disciplined 4-Gate testing thresholds governing live promotion (`[REQ-CVA-21]`)."""

    require_passing_gate: bool = True
    min_map50: float = 0.50
    min_counting_accuracy_pct: float = 85.0
    min_live_fps: float = 5.0
    min_mota: float = 50.0
    min_idf1: float = 70.0
    max_id_switch_rate: float = 10.0


@dataclass(frozen=True)
class AnnotationCvatConfig:
    """CPU-only CVAT bridge & anti-leakage parameters (`[REQ-MLC-02]`, `[REQ-MLC-03]`)."""

    test_skip_prelabel: bool = True
    sahi_tile_size: int = 640
    sahi_overlap: float = 0.2
    dhash_threshold: int = 4
    cvat_url: str = "http://127.0.0.1:8080"


@dataclass(frozen=True)
class LifecycleConfig:
    """Full 7-component CCTV lifecycle configuration (`configs/lifecycle.yaml`)."""

    model_routing: ModelRoutingConfig
    fps_profile: FPSProfileConfig
    photometric: PhotometricConfig
    promotion_gates: PromotionGateConfig
    annotation_cvat: AnnotationCvatConfig = field(default_factory=AnnotationCvatConfig)


def _repo_root() -> Path:
    return get_repo_root()


def _deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], val)
        else:
            merged[key] = val
    return merged


def _is_relative_path(value: str) -> bool:
    return bool(value) and not value.startswith("/") and ":" not in value


def expand_env_value(
    raw: str,
    *,
    extra_env: Mapping[str, str | None] | None = None,
) -> str:
    """Expand `${VAR:-default}` and `${VAR}` placeholders, decrypting `ENC(...)` values."""
    master_key = (
        os.environ.get("APP_MASTER_KEY", "").strip()
        or (str(extra_env.get("APP_MASTER_KEY") or "").strip() if extra_env is not None else "")
        or None
    )

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2) if match.group(2) is not None else ""
        env_val = os.environ.get(var_name)
        if env_val in (None, "") and extra_env is not None:
            raw_extra = extra_env.get(var_name)
            env_val = str(raw_extra) if raw_extra is not None else None
        chosen = env_val if env_val not in (None, "") else default_val
        return decrypt_if_encrypted(chosen, master_key=master_key)

    expanded = _ENV_PLACEHOLDER_RE.sub(_replace, raw)
    return decrypt_if_encrypted(expanded, master_key=master_key)


def _expand_tree(
    node: Any,
    *,
    extra_env: Mapping[str, str | None] | None = None,
) -> Any:
    if isinstance(node, str):
        return expand_env_value(node, extra_env=extra_env)
    if isinstance(node, list):
        return [_expand_tree(item, extra_env=extra_env) for item in node]
    if isinstance(node, dict):
        return {k: _expand_tree(v, extra_env=extra_env) for k, v in node.items()}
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

    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigValidationError(f"Expected top-level mapping in {cfg_path}")

    if not expand_env:
        return data

    ws_root = resolve_config_workspace_root(cfg_path, default_root=_repo_root())
    extra_env = read_dotenv_values(ws_root / ".env")
    return _expand_tree(data, extra_env=extra_env)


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
    if scale not in VALID_YOLO_SCALES:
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

    ws_root = resolve_config_workspace_root(cfg_path, default_root=_repo_root())
    dotenv_device = str(read_dotenv_values(ws_root / ".env").get("YOLO_DEVICE") or "").strip()
    device = str(
        raw.get("device")
        or os.environ.get("YOLO_DEVICE", "").strip()
        or dotenv_device
        or "cuda:0"
    ).strip()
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

    lost_hold_s = float(raw.get("lost_hold_seconds", 1.2))
    min_trk_frames = max(1, int(raw.get("min_track_frames", 2)))

    return TrackerConfig(
        tracker_type=tracker_type,
        track_high_thresh=float(raw.get("track_high_thresh", 0.5)),
        track_low_thresh=float(raw.get("track_low_thresh", 0.1)),
        new_track_thresh=float(raw.get("new_track_thresh", 0.6)),
        track_buffer=track_buffer,
        match_thresh=float(raw.get("match_thresh", 0.8)),
        fuse_score=bool(raw.get("fuse_score", True)),
        lost_hold_seconds=lost_hold_s,
        min_track_frames=min_trk_frames,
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

            anchor_mode = str(line_item.get("anchor_mode", "centroid")).strip().lower()
            if anchor_mode not in {"centroid", "bottom_center"}:
                raise ConfigValidationError(
                    f"Counting line {line_name!r} invalid anchor_mode={anchor_mode!r}; "
                    "expected 'centroid' or 'bottom_center'."
                )

            hysteresis_px = float(line_item.get("hysteresis_px", 0.0))
            if hysteresis_px < 0.0:
                raise ConfigValidationError(
                    f"Counting line {line_name!r} hysteresis_px must be >= 0, got {hysteresis_px}."
                )

            confirm_frames = int(line_item.get("confirm_frames", 1))
            if confirm_frames < 1:
                raise ConfigValidationError(
                    f"Counting line {line_name!r} confirm_frames must be >= 1, got {confirm_frames}."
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
                    anchor_mode=anchor_mode,
                    hysteresis_px=hysteresis_px,
                    confirm_frames=confirm_frames,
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


def collect_reproducibility_versions() -> dict[str, str]:
    """Return pinned runtime versions for thesis E1-E4 reproducibility records."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for dist_name in (
        "ultralytics",
        "torch",
        "opencv-python",
        "numpy",
        "scipy",
        "motmetrics",
        "SQLAlchemy",
        "alembic",
        "Flask",
    ):
        try:
            versions[dist_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            versions[dist_name] = "not_installed"
    return versions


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


def _normalize_yolo_scale(raw_scale: str, field_name: str) -> str:
    cleaned = str(raw_scale).strip().lower()
    if cleaned.endswith(".pt"):
        cleaned = cleaned[:-3]
    if cleaned not in VALID_YOLO_SCALES:
        raise ConfigValidationError(
            f"{field_name} must be one of {sorted(VALID_YOLO_SCALES)}, got {raw_scale!r}."
        )
    return cleaned


def load_lifecycle_config(
    path: str | Path | None = None,
    *,
    override_path: str | Path | None = None,
) -> LifecycleConfig:
    """Load `configs/lifecycle.yaml` merged with optional `data/runtime/lifecycle.override.yaml`."""
    cfg_path = Path(path) if path is not None else (_repo_root() / "configs" / "lifecycle.yaml")
    resolved_cfg = cfg_path.resolve()
    eff_override: Path | None = None
    if override_path is not None:
        eff_override = Path(override_path)
    elif resolved_cfg.name == "lifecycle.yaml" and resolved_cfg.parent.name == "configs":
        eff_override = lifecycle_override_path(resolved_cfg.parent.parent)

    has_base = cfg_path.is_file()
    has_override = bool(eff_override is not None and eff_override.is_file())
    if not has_base and not has_override:
        return LifecycleConfig(
            model_routing=ModelRoutingConfig(),
            fps_profile=FPSProfileConfig(),
            photometric=PhotometricConfig(),
            promotion_gates=PromotionGateConfig(),
        )

    raw_lc: dict[str, Any] = {}
    if has_base:
        base_lc = load_yaml_config(cfg_path).get("lifecycle") or {}
        if not isinstance(base_lc, dict):
            raise ConfigValidationError(f"Invalid 'lifecycle' mapping in {cfg_path}")
        raw_lc = dict(base_lc)

    if has_override and eff_override is not None:
        ovr_lc = load_yaml_config(eff_override).get("lifecycle") or {}
        if not isinstance(ovr_lc, dict):
            raise ConfigValidationError(f"Invalid 'lifecycle' mapping in {eff_override}")
        raw_lc = _deep_merge_dict(raw_lc, ovr_lc)

    aug_raw = raw_lc.get("training_augmentation") or {}
    if aug_raw.get("amp", False) is not False or aug_raw.get("half", False) is not False:
        raise ConfigValidationError(
            "GTX 1080 Pascal GP104 requires FP32 lifecycle training (amp=False, half=False)."
        )

    mr_raw = raw_lc.get("model_routing") or {}
    pre_ann = _normalize_yolo_scale(
        str(mr_raw.get("pre_annotation_model", "yolov8m")), "pre_annotation_model"
    )
    train_scale = _normalize_yolo_scale(
        str(mr_raw.get("training_base_scale", "yolov8s")), "training_base_scale"
    )
    eval_cand = mr_raw.get("evaluation_candidate_model_id")
    active_det = mr_raw.get("active_live_detector_model_id")

    fps_raw = raw_lc.get("fps_profile") or {}
    native_fps = float(fps_raw.get("native_fps", 25.0))
    sample_fps = float(fps_raw.get("sample_fps", 2.0))
    if native_fps <= 0.0 or sample_fps <= 0.0:
        raise ConfigValidationError("native_fps and sample_fps must be positive.")

    ph_raw = raw_lc.get("photometric") or {}
    raw_poly = ph_raw.get("roi_polygon_normalized") or []
    poly_pts: list[tuple[float, float]] = []
    for pt in raw_poly:
        if isinstance(pt, dict):
            poly_pts.append((float(pt["x"]), float(pt["y"])))
        elif isinstance(pt, (list, tuple)) and len(pt) == 2:
            poly_pts.append((float(pt[0]), float(pt[1])))

    pg_raw = raw_lc.get("promotion_gates") or {}
    cv_raw = raw_lc.get("annotation_cvat") or {}
    return LifecycleConfig(
        model_routing=ModelRoutingConfig(
            pre_annotation_model=pre_ann,
            training_base_scale=train_scale,
            evaluation_candidate_model_id=int(eval_cand) if eval_cand is not None else None,
            active_live_detector_model_id=int(active_det) if active_det is not None else None,
        ),
        fps_profile=FPSProfileConfig(
            native_fps=native_fps,
            sample_fps=sample_fps,
            lost_hold_seconds=float(fps_raw.get("lost_hold_seconds", 1.2)),
            drop_frames_when_behind=bool(fps_raw.get("drop_frames_when_behind", True)),
            min_track_frames=max(1, int(fps_raw.get("min_track_frames", 2))),
        ),
        photometric=PhotometricConfig(
            enable_low_light_clahe=bool(ph_raw.get("enable_low_light_clahe", True)),
            clahe_luma_threshold=float(ph_raw.get("clahe_luma_threshold", 65.0)),
            clahe_clip_limit=float(ph_raw.get("clahe_clip_limit", 2.0)),
            enable_weather_dehaze=bool(ph_raw.get("enable_weather_dehaze", False)),
            min_box_area_px=float(ph_raw.get("min_box_area_px", 36.0)),
            max_aspect_ratio=float(ph_raw.get("max_aspect_ratio", 6.5)),
            roi_polygon_normalized=tuple(poly_pts),
        ),
        promotion_gates=PromotionGateConfig(
            require_passing_gate=bool(pg_raw.get("require_passing_gate", True)),
            min_map50=float(pg_raw.get("min_map50", 0.50)),
            min_counting_accuracy_pct=float(pg_raw.get("min_counting_accuracy_pct", 85.0)),
            min_live_fps=float(pg_raw.get("min_live_fps", 5.0)),
            min_mota=float(pg_raw.get("min_mota", 50.0)),
            min_idf1=float(pg_raw.get("min_idf1", 70.0)),
            max_id_switch_rate=float(pg_raw.get("max_id_switch_rate", 10.0)),
        ),
        annotation_cvat=AnnotationCvatConfig(
            test_skip_prelabel=bool(cv_raw.get("test_skip_prelabel", True)),
            sahi_tile_size=max(320, int(cv_raw.get("sahi_tile_size", 640))),
            sahi_overlap=float(cv_raw.get("sahi_overlap", 0.2)),
            dhash_threshold=max(0, int(cv_raw.get("dhash_threshold", 4))),
            cvat_url=str(cv_raw.get("cvat_url", "http://127.0.0.1:8080")),
        ),
    )


def save_lifecycle_config(cfg: LifecycleConfig, path: str | Path | None = None) -> Path:
    """Persist validated `LifecycleConfig` (defaults to `data/runtime/lifecycle.override.yaml`)."""
    pre_ann = _normalize_yolo_scale(cfg.model_routing.pre_annotation_model, "pre_annotation_model")
    train_scale = _normalize_yolo_scale(
        cfg.model_routing.training_base_scale, "training_base_scale"
    )
    native_fps = float(cfg.fps_profile.native_fps)
    sample_fps = float(cfg.fps_profile.sample_fps)
    if native_fps <= 0.0 or sample_fps <= 0.0:
        raise ConfigValidationError("native_fps and sample_fps must be positive.")

    cfg_path = Path(path) if path is not None else lifecycle_override_path(_repo_root())
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "lifecycle": {
            "model_routing": {
                "pre_annotation_model": pre_ann,
                "training_base_scale": train_scale,
                "evaluation_candidate_model_id": cfg.model_routing.evaluation_candidate_model_id,
                "active_live_detector_model_id": cfg.model_routing.active_live_detector_model_id,
            },
            "fps_profile": {
                "native_fps": float(cfg.fps_profile.native_fps),
                "sample_fps": float(cfg.fps_profile.sample_fps),
                "lost_hold_seconds": float(cfg.fps_profile.lost_hold_seconds),
                "drop_frames_when_behind": bool(cfg.fps_profile.drop_frames_when_behind),
                "min_track_frames": int(cfg.fps_profile.min_track_frames),
            },
            "photometric": {
                "enable_low_light_clahe": bool(cfg.photometric.enable_low_light_clahe),
                "clahe_luma_threshold": float(cfg.photometric.clahe_luma_threshold),
                "clahe_clip_limit": float(cfg.photometric.clahe_clip_limit),
                "enable_weather_dehaze": bool(cfg.photometric.enable_weather_dehaze),
                "min_box_area_px": float(cfg.photometric.min_box_area_px),
                "max_aspect_ratio": float(cfg.photometric.max_aspect_ratio),
                "roi_polygon_normalized": [
                    [float(x), float(y)] for x, y in cfg.photometric.roi_polygon_normalized
                ],
            },
            "training_augmentation": {
                "profile": "campus_lighting",
                "amp": False,
                "half": False,
                "hsv_h": 0.015,
                "hsv_s": 0.65,
                "hsv_v": 0.45,
                "erasing": 0.25,
                "mosaic": 1.0,
                "fliplr": 0.5,
            },
            "promotion_gates": {
                "require_passing_gate": bool(cfg.promotion_gates.require_passing_gate),
                "min_map50": float(cfg.promotion_gates.min_map50),
                "min_counting_accuracy_pct": float(
                    cfg.promotion_gates.min_counting_accuracy_pct
                ),
                "min_live_fps": float(cfg.promotion_gates.min_live_fps),
                "min_mota": float(cfg.promotion_gates.min_mota),
                "min_idf1": float(cfg.promotion_gates.min_idf1),
                "max_id_switch_rate": float(cfg.promotion_gates.max_id_switch_rate),
            },
            "annotation_cvat": {
                "test_skip_prelabel": bool(cfg.annotation_cvat.test_skip_prelabel),
                "sahi_tile_size": int(cfg.annotation_cvat.sahi_tile_size),
                "sahi_overlap": float(cfg.annotation_cvat.sahi_overlap),
                "dhash_threshold": int(cfg.annotation_cvat.dhash_threshold),
                "cvat_url": str(cfg.annotation_cvat.cvat_url),
            },
        }
    }
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return cfg_path
