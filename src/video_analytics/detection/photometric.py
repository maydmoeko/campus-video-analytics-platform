"""Illumination pre-conditioning (`LAB-CLAHE`) and ROI / shadow-reflection filter (`[REQ-CVA-19]`).

Addresses campus CCTV environmental challenges (`အလင်း၊ အမှောင်၊ ပုံရိပ်ယောင်`):
  1. Fast `8x`-subsampled luminance gate (`< 0.1 ms` on `1280x720`) applying `LAB` `L`-channel
     `CLAHE` strictly when `mean_luma < clahe_luma_threshold` (leaving daylight frames untouched).
  2. Active roadway/walkway polygon `ROI` + `min_box_area_px` + `max_aspect_ratio` filter
     suppressing wall/glass reflections and elongated ground shadows before tracking.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from video_analytics.common.config import PhotometricConfig
from video_analytics.detection.yolo_detector import Detection


class PhotometricPreconditioner:
    """Luminance-gated `LAB` `L`-channel CLAHE enhancer for low-light/night CCTV streams."""

    def __init__(
        self,
        *,
        enable_low_light_clahe: bool = True,
        clahe_luma_threshold: float = 65.0,
        clahe_clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
    ) -> None:
        self.enable_low_light_clahe = bool(enable_low_light_clahe)
        self.clahe_luma_threshold = float(clahe_luma_threshold)
        self.clahe_clip_limit = max(0.5, float(clahe_clip_limit))
        self.tile_grid_size = tile_grid_size
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.tile_grid_size,
        )

    @classmethod
    def from_config(cls, cfg: PhotometricConfig) -> PhotometricPreconditioner:
        return cls(
            enable_low_light_clahe=cfg.enable_low_light_clahe,
            clahe_luma_threshold=cfg.clahe_luma_threshold,
            clahe_clip_limit=cfg.clahe_clip_limit,
        )

    @staticmethod
    def estimate_mean_luma(frame_bgr: np.ndarray) -> float:
        """Estimate ITU-R BT.601 luminance via `8x` spatial stride (`< 0.1 ms`)."""
        sub = frame_bgr[::8, ::8]
        b = sub[:, :, 0].astype(np.float32)
        g = sub[:, :, 1].astype(np.float32)
        r = sub[:, :, 2].astype(np.float32)
        return float((0.114 * b + 0.587 * g + 0.299 * r).mean())

    def apply_with_meta(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return `(conditioned_frame, clahe_applied)` without mutating `frame_bgr`."""
        if not self.enable_low_light_clahe:
            return frame_bgr, False

        mean_luma = self.estimate_mean_luma(frame_bgr)
        if mean_luma >= self.clahe_luma_threshold:
            return frame_bgr, False

        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_enhanced = self._clahe.apply(l_chan)
        merged = cv2.merge((l_enhanced, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), True

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Apply low-light `LAB-CLAHE` if frame luminance falls below `clahe_luma_threshold`."""
        out, _ = self.apply_with_meta(frame_bgr)
        return out


def filter_detections_by_roi_and_geometry(
    detections: Sequence[Detection],
    *,
    frame_size: tuple[int, int],
    roi_polygon_norm: Sequence[tuple[float, float]] | None = None,
    min_box_area_px: float = 0.0,
    max_aspect_ratio: float = 10.0,
) -> list[Detection]:
    """Filter out wall/glass reflection boxes outside `roi_polygon_norm` and elongated shadow strips."""
    if not detections:
        return []

    fw, fh = frame_size
    scaled_poly: np.ndarray | None = None
    if roi_polygon_norm and len(roi_polygon_norm) >= 3 and fw > 0 and fh > 0:
        scaled_poly = np.array(
            [[float(nx) * fw, float(ny) * fh] for nx, ny in roi_polygon_norm],
            dtype=np.float32,
        )

    kept: list[Detection] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw <= 0.0 or bh <= 0.0:
            continue

        area = bw * bh
        if min_box_area_px > 0.0 and area < min_box_area_px:
            continue

        if max_aspect_ratio > 0.0:
            ar = max(bw / bh, bh / bw)
            if ar > max_aspect_ratio:
                continue

        if scaled_poly is not None:
            cx, cy = det.centroid
            inside = cv2.pointPolygonTest(scaled_poly, (float(cx), float(cy)), False)
            if inside < 0.0:
                continue

        kept.append(det)
    return kept

