"""Singleton YOLOv8 FP32 object detector supporting Campus6 (`nc=6`) and COCO (`nc=80`) weights."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from video_analytics.common.config import (
    EXPECTED_CAMPUS_CLASSES,
    VALID_YOLO_SCALES,
    ConfigValidationError,
    ModelConfig,
    load_model_config,
)
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.common.paths import get_repo_root


@dataclass(frozen=True)
class Detection:
    """Single 2D object detection normalized to the 6 Campus classes (`0..5`)."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


class DetectorProtocol(Protocol):
    """Pluggable detector contract for `PipelineOrchestrator` and unit tests."""

    def detect(
        self, frame: np.ndarray, *, conf_threshold: float | None = None
    ) -> list[Detection]:
        """Run object detection on a single BGR frame."""


def _resolve_fp32_predict_kwargs() -> dict[str, Any]:
    """Return FP32 inference kwargs compatible across `ultralytics>=8.1,<9.0`.

    Ultralytics >=8.4 replaced `half` with `quantize` in `DEFAULT_CFG_DICT` and logs a
    deprecation warning when `half` is passed; earlier 8.x releases only recognize `half`.
    """
    try:
        import ultralytics.cfg as ultra_cfg
    except Exception:
        return {"quantize": 32}

    default_cfg = getattr(ultra_cfg, "DEFAULT_CFG_DICT", None)
    if not isinstance(default_cfg, Mapping):
        return {"quantize": 32}

    if "quantize" in default_cfg:
        aliases = getattr(ultra_cfg, "QUANTIZE_ALIASES", None)
        if isinstance(aliases, Mapping):
            if "32" in aliases:
                return {"quantize": aliases["32"]}
            if "fp32" in aliases:
                return {"quantize": aliases["fp32"]}
            return {"quantize": default_cfg.get("quantize")}
        return {"quantize": 32}
    if "half" in default_cfg:
        return {"half": False}
    return {}


class YOLODetector:
    """Singleton Ultralytics YOLOv8 wrapper enforcing FP32 (`quantize=32` / `half=False`) on Pascal GTX 1080."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        repo_root: Path | None = None,
    ) -> None:
        self.config = config or load_model_config()
        if self.config.half is not False:
            raise ConfigValidationError(
                "GTX 1080 Pascal GP104 requires FP32 inference (half=False)."
            )
        self._repo_root = repo_root or get_repo_root()
        self._model = None
        self._num_model_classes: int | None = None
        self._fp32_predict_kwargs: dict[str, Any] | None = None

    @staticmethod
    def resolve_campus_class_id(
        raw_class_id: int,
        *,
        num_model_classes: int,
        cfg: ModelConfig,
    ) -> int | None:
        """Map raw model class index to Campus6 `0..5` (identity for `nc=6`, remapped for `nc=80`)."""
        if num_model_classes == len(EXPECTED_CAMPUS_CLASSES):
            return raw_class_id if raw_class_id in cfg.classes else None
        return cfg.coco_class_map.get(raw_class_id)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        weights_file = self._repo_root / self.config.weights_path
        is_official_scale = (
            self.config.scale in VALID_YOLO_SCALES
            and weights_file.name == f"{self.config.scale}.pt"
        )
        if weights_file.is_file() or is_official_scale:
            target_weights = str(weights_file)
        else:
            raise FileNotFoundError(
                f"Detector weights file not found at {self.config.weights_path!r}. "
                "Place the .pt checkpoint under models/weights/ or select a cached model."
            )

        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Optional ML extra 'ultralytics' is not installed. "
                "Install GPU/ML extras via `make install-ml` or `pip install -e '.[ml]'`."
            ) from exc

        if is_official_scale and not weights_file.is_file():
            weights_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            self._model = YOLO(target_weights)
        except Exception as exc:
            raise FileNotFoundError(
                f"Unable to load YOLOv8 weights {self.config.weights_path!r} ({exc}). "
                "Verify the .pt file exists under models/weights/."
            ) from exc
        names = getattr(self._model, "names", None) or {}
        self._num_model_classes = len(names) if names else 80

    def detect(
        self,
        frame: np.ndarray,
        *,
        conf_threshold: float | None = None,
    ) -> list[Detection]:
        """Run single-frame FP32 inference and return Campus6-filtered detections."""
        self._ensure_loaded()
        assert self._model is not None and self._num_model_classes is not None

        eff_conf = (
            float(self.config.conf_threshold)
            if conf_threshold is None
            else max(1e-4, min(1.0, float(conf_threshold)))
        )

        raw_dev = str(self.config.device or "auto").strip()
        eff_device = (
            detect_host_hardware().recommended_device
            if raw_dev.lower() == "auto"
            else raw_dev
        )
        if self._fp32_predict_kwargs is None:
            self._fp32_predict_kwargs = _resolve_fp32_predict_kwargs()
        results = self._model.predict(
            source=frame,
            imgsz=self.config.imgsz,
            conf=eff_conf,
            iou=self.config.iou_threshold,
            device=eff_device,
            verbose=False,
            **self._fp32_predict_kwargs,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        conf_arr = boxes.conf.detach().cpu().numpy()
        cls_arr = boxes.cls.detach().cpu().numpy().astype(int)

        detections: list[Detection] = []
        for idx in range(len(cls_arr)):
            campus_cls = self.resolve_campus_class_id(
                int(cls_arr[idx]),
                num_model_classes=self._num_model_classes,
                cfg=self.config,
            )
            if campus_cls is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy_arr[idx])
            detections.append(
                Detection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(conf_arr[idx]),
                    class_id=campus_cls,
                    class_name=self.config.classes[campus_cls],
                )
            )
        return detections


def invoke_detector(
    detector: Any,
    frame: np.ndarray,
    *,
    conf_threshold: float | None = None,
) -> list[Detection]:
    """Call `detector.detect` passing `conf_threshold` when supported by the callee."""
    if conf_threshold is None:
        return list(detector.detect(frame))
    detect_fn = detector.detect
    try:
        params = inspect.signature(detect_fn).parameters
        accepts_kw = "conf_threshold" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_kw = False
    if accepts_kw:
        return list(detect_fn(frame, conf_threshold=float(conf_threshold)))
    return list(detect_fn(frame))


