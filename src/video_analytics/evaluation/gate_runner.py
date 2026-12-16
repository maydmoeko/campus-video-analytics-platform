"""Disciplined 4-Gate Dataset & Model Testing Runner (`[REQ-CVA-21]`, `[REQ-RCA-01]`, `SPEC-003`).

Executes the 4 mandatory certification gates before a trained `ModelVersion` is promoted
to `active_live_detector`:
  * **Gate T1 (Dataset & Split Hygiene):** Zero session-batch split leakage, zero malformed/OOB
    labels, and Hard-Negative shadow/reflection frame inventory.
  * **Gate T2 (Stratified Held-Out Detection):** Full `[0.001, 1.0]` PR curve sweep for
    `mAP@0.5` / `mAP@0.5:0.95` and `AP_small/medium/large`, plus operating-confidence
    Precision, Recall, F1, `7x7` confusion matrix, per-condition slices, and Hard-Negative FP audit.
  * **Gate T3 (Multi-Object Tracking & CCTV FPS Stress Test):** Full-pipeline timing
    (`avg_fps`, `latency_ms`, `latency_p50/p95/p99_ms`), CLEAR `MOTA`, global trajectory Hungarian
    `IDF1`, and `IDSW%` across `stride=1` and `stride=2`. Missing/empty GT strictly fails.
  * **Gate T4 (Directional IN/OUT Gate Counting Validation):** Runs `VirtualLineCounter` against
    manual ground-truth counts, persists append-only `EvaluationRun` + `EvaluationMetricByClass` +
    `CountValidation` rows, and stamps certification metadata on `ModelVersion.config`.
    Zero crossings or missing `expected_counts` strictly fails Gate T4.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import platform
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.capture.video_source import OpenCVVideoSource
from video_analytics.common.config import (
    EXPECTED_CAMPUS_CLASSES,
    PromotionGateConfig,
)
import video_analytics.common.hardware as _hardware_mod
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.common.math_utils import (
    compute_iou_matrix,
    linear_sum_assignment,
    match_with_gate,
)
from video_analytics.common.paths import ProjectPaths
from video_analytics.counting.virtual_line import VirtualLineCounter
from video_analytics.dataset.curation import (
    infer_condition_tag,
    profile_dataset,
    verify_dataset_manifest,
)
from video_analytics.detection.photometric import (
    PhotometricPreconditioner,
    apply_synthetic_low_light,
    filter_detections_by_roi_and_geometry,
    validate_synthetic_low_light_gamma,
)
from video_analytics.detection.yolo_detector import (
    Detection,
    DetectorProtocol,
    invoke_detector,
)
from video_analytics.evaluation import (
    compute_aggregate_counting_metrics,
    compute_counting_accuracy,
    compute_id_switch_rate,
    compute_idf1,
    compute_mota,
)
from video_analytics.pipeline.orchestrator import counting_line_row_to_spec
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.session import session_scope
from video_analytics.tracking.bytetrack_wrapper import ByteTrackerWrapper

_SMALL_AREA_MAX = 1024.0   # < 32^2 px^2
_MEDIUM_AREA_MAX = 9216.0  # < 96^2 px^2
_SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("ap_small", 0.0, _SMALL_AREA_MAX),
    ("ap_medium", _SMALL_AREA_MAX, _MEDIUM_AREA_MAX),
    ("ap_large", _MEDIUM_AREA_MAX, float("inf")),
)


def _box_iou_xyxy(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _cuda_sync_if_loaded() -> None:
    """Synchronize CUDA stream for accurate timing only when PyTorch CUDA is already loaded."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda_ns = getattr(torch_mod, "cuda", None)
        if cuda_ns is not None and cuda_ns.is_available():
            cuda_ns.synchronize()
    except Exception:
        return


def _summarize_stage_ms(samples: Sequence[float]) -> dict[str, float]:
    """Aggregate per-stage millisecond timings into mean/p50/p95/p99 (`[REQ-018.1-05]`)."""
    if not samples:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def load_mot11_gt_sequence(
    gt_path: str | Path,
    *,
    num_frames: int | None = None,
    one_based_class_ids: bool = True,
) -> list[list[tuple[int, int, tuple[float, float, float, float]]]]:
    """Parse a CVAT MOT 1.1 `gt.txt` file (or folder containing `gt/gt.txt`) into Gate T3 tracks."""
    p = Path(gt_path)
    if p.is_dir():
        if (p / "gt" / "gt.txt").is_file():
            p = p / "gt" / "gt.txt"
        elif (p / "gt.txt").is_file():
            p = p / "gt.txt"
    if not p.is_file():
        raise FileNotFoundError(f"MOT 1.1 ground-truth file not found: {p}")

    by_frame: dict[int, list[tuple[int, int, tuple[float, float, float, float]]]] = defaultdict(list)
    max_frame_idx = -1
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [tok.strip() for tok in line.split(",")]
        if len(parts) < 6:
            continue
        frame_idx = int(float(parts[0])) - 1
        if frame_idx < 0:
            continue
        track_id = int(float(parts[1]))
        x1 = float(parts[2])
        y1 = float(parts[3])
        bw = float(parts[4])
        bh = float(parts[5])
        if bw <= 0.0 or bh <= 0.0:
            continue
        conf = float(parts[6]) if len(parts) >= 7 and parts[6] != "" else 1.0
        if conf <= 0.0:
            continue
        raw_cls = int(float(parts[7])) if len(parts) >= 8 and parts[7] != "" else 1
        class_id = (raw_cls - 1) if one_based_class_ids else raw_cls
        if class_id not in EXPECTED_CAMPUS_CLASSES:
            continue
        by_frame[frame_idx].append((track_id, class_id, (x1, y1, x1 + bw, y1 + bh)))
        if frame_idx > max_frame_idx:
            max_frame_idx = frame_idx

    total_len = max(int(num_frames or 0), max_frame_idx + 1)
    return [by_frame.get(i, []) for i in range(total_len)]


def _compute_prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    if tp == 0 and fp == 0 and fn == 0:
        return 0.0, 0.0, 0.0
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def _compute_ap_single_class(
    scored_preds: Sequence[tuple[float, int, tuple[float, float, float, float]]],
    gt_by_img: dict[int, list[tuple[float, float, float, float]]],
    iou_thresh: float = 0.50,
    *,
    area_range: tuple[float, float] | None = None,
) -> float | None:
    """Compute continuous all-point VOC/COCO AP at ``iou_thresh`` for a single class."""
    target_gt: dict[int, list[tuple[float, float, float, float]]] = {}
    ignore_gt: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    total_gt = 0
    for img_id, boxes in gt_by_img.items():
        in_rng: list[tuple[float, float, float, float]] = []
        for box in boxes:
            if area_range is None or (area_range[0] <= _box_area(box) < area_range[1]):
                in_rng.append(box)
            else:
                ignore_gt[img_id].append(box)
        if in_rng:
            target_gt[img_id] = in_rng
            total_gt += len(in_rng)

    if total_gt == 0:
        return None
    if not scored_preds:
        return 0.0

    ordered = sorted(scored_preds, key=lambda item: item[0], reverse=True)
    matched: dict[int, set[int]] = defaultdict(set)
    matched_ignored: dict[int, set[int]] = defaultdict(set)
    tp_flags: list[float] = []
    fp_flags: list[float] = []

    for _conf, img_id, pbox in ordered:
        gts = target_gt.get(img_id, [])
        used = matched[img_id]
        best_iou = 0.0
        best_idx = -1
        for g_idx, gbox in enumerate(gts):
            if g_idx in used:
                continue
            val = _box_iou_xyxy(pbox, gbox)
            if val > best_iou:
                best_iou = val
                best_idx = g_idx
        if best_idx >= 0 and best_iou >= iou_thresh:
            used.add(best_idx)
            tp_flags.append(1.0)
            fp_flags.append(0.0)
            continue

        if area_range is not None:
            # Ignore detections that match a GT in another area bucket or lie outside area_range
            matched_other = False
            ign_used = matched_ignored[img_id]
            for ig_idx, ig_box in enumerate(ignore_gt.get(img_id, [])):
                if ig_idx in ign_used:
                    continue
                if _box_iou_xyxy(pbox, ig_box) >= iou_thresh:
                    ign_used.add(ig_idx)
                    matched_other = True
                    break
            p_area = _box_area(pbox)
            if matched_other or not (area_range[0] <= p_area < area_range[1]):
                continue

        tp_flags.append(0.0)
        fp_flags.append(1.0)

    if not tp_flags:
        return 0.0

    tp_cum = np.cumsum(tp_flags, dtype=np.float64)
    fp_cum = np.cumsum(fp_flags, dtype=np.float64)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    change_pts = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change_pts + 1] - mrec[change_pts]) * mpre[change_pts + 1]))


class GateEvaluationRunner:
    """Executes Gates `T1..T4` and records Domain 3 evaluation & certification rows."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        repo_root: Path,
        dataset_rel_dir: str | None = None,
        dataset_yaml_rel: str | None = None,
        promotion_thresholds: PromotionGateConfig | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.repo_root = Path(repo_root).resolve()
        self.paths = ProjectPaths(self.repo_root)
        self.dataset_yaml_rel = (
            str(dataset_yaml_rel).strip().replace("\\", "/").strip("/")
            if dataset_yaml_rel is not None
            else None
        )
        self._yaml_split_files: dict[str, Path] = {}
        yaml_cfg: dict[str, Any] = {}
        yaml_abs: Path | None = None
        if self.dataset_yaml_rel:
            raw_y = Path(self.dataset_yaml_rel)
            if raw_y.is_absolute() or ":" in self.dataset_yaml_rel:
                raise ValueError(
                    f"dataset_yaml_rel must be repo-relative, got {dataset_yaml_rel!r}."
                )
            yaml_abs = (self.repo_root / raw_y).resolve()
            if self.repo_root not in yaml_abs.parents and yaml_abs != self.repo_root:
                raise ValueError(
                    f"dataset_yaml_rel must stay inside repo_root ({self.repo_root}), got {dataset_yaml_rel!r}."
                )
            if yaml_abs.is_file():
                try:
                    loaded = yaml.safe_load(yaml_abs.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        yaml_cfg = loaded
                except Exception:
                    yaml_cfg = {}

        if dataset_rel_dir is not None:
            self.dataset_rel_dir = dataset_rel_dir.strip("/")
        elif self.dataset_yaml_rel is not None:
            raw_yaml_path = str(yaml_cfg.get("path") or "").strip()
            resolved_ds_dir: Path | None = None
            if raw_yaml_path and raw_yaml_path != ".":
                p_obj = Path(raw_yaml_path)
                if p_obj.is_absolute():
                    cand_dir = p_obj.resolve()
                else:
                    repo_cand = (self.repo_root / p_obj).resolve()
                    parent_cand = (
                        (yaml_abs.parent / p_obj).resolve()
                        if yaml_abs is not None
                        else repo_cand
                    )
                    cand_dir = repo_cand if repo_cand.is_dir() else (
                        parent_cand if parent_cand.is_dir() else repo_cand
                    )
                if self.repo_root not in cand_dir.parents and cand_dir != self.repo_root:
                    raise ValueError(
                        f"Dataset YAML path {raw_yaml_path!r} escapes repo_root ({self.repo_root})."
                    )
                resolved_ds_dir = cand_dir
            if resolved_ds_dir is not None:
                rel_p = resolved_ds_dir.relative_to(self.repo_root).as_posix().strip("/")
                self.dataset_rel_dir = "" if rel_p == "." else rel_p
            else:
                parent_rel = Path(self.dataset_yaml_rel).parent.as_posix().strip("/")
                self.dataset_rel_dir = "" if parent_rel == "." else parent_rel
        else:
            self.dataset_rel_dir = self.paths.active_dataset_rel

        self.dataset_dir = (self.repo_root / self.dataset_rel_dir).resolve()
        if self.repo_root not in self.dataset_dir.parents and self.dataset_dir != self.repo_root:
            raise ValueError(
                f"Resolved dataset_dir {self.dataset_dir} escapes repo_root ({self.repo_root})."
            )

        for sp_key in ("train", "val", "test"):
            raw_sp = yaml_cfg.get(sp_key)
            if isinstance(raw_sp, str) and raw_sp.strip():
                sp_p = Path(raw_sp.strip())
                if sp_p.is_absolute():
                    sp_abs = sp_p.resolve()
                else:
                    ds_sp = (self.dataset_dir / sp_p).resolve()
                    repo_sp = (self.repo_root / sp_p).resolve()
                    sp_abs = ds_sp if ds_sp.is_file() else (repo_sp if repo_sp.is_file() else ds_sp)
                if self.repo_root in sp_abs.parents or sp_abs == self.repo_root:
                    self._yaml_split_files[sp_key] = sp_abs

        self.thresholds = promotion_thresholds or PromotionGateConfig()

    def _uses_configured_active_dataset(self) -> bool:
        return self.dataset_dir == self.paths.active_dataset_dir.resolve()

    def _split_file_for(self, split_name: str) -> Path:
        if split_name in self._yaml_split_files:
            return self._yaml_split_files[split_name]
        if self._uses_configured_active_dataset():
            return self.paths.split_path(split_name)
        return self.dataset_dir / "splits" / f"{split_name}.txt"

    def _load_annotations_meta(self) -> dict[str, dict[str, Any]]:
        meta_file = self.dataset_dir / "annotations_meta.json"
        if meta_file.is_file():
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("frames"), dict):
                    return raw["frames"]
            except Exception:
                pass
        return {}

    def _run_gate_t1(self, meta_frames: dict[str, dict[str, Any]]) -> dict[str, Any]:
        if not self.dataset_dir.is_dir():
            return {
                "passed": False,
                "total_images": 0,
                "session_split_overlaps": 0,
                "annotation_issues": 0,
                "hard_negative_frames": 0,
            }
        prof = profile_dataset(self.dataset_dir, repo_root=self.repo_root)
        overlaps = len(prof["near_duplicates"]["session_split_overlaps"])
        issues = int(prof["annotation_issues"]["total"])
        hard_neg = sum(
            1 for v in meta_frames.values() if bool(v.get("is_hard_negative"))
        )
        unreviewed_eval = 0
        for sp_name in ("val", "test"):
            sp_file = self._split_file_for(sp_name)
            if not sp_file.is_file():
                continue
            for ln in sp_file.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if not s:
                    continue
                fname = Path(s.replace("\\", "/")).name
                fm = meta_frames.get(fname) or {}
                src = str(fm.get("label_source") or "curated").strip().lower()
                rev = bool(fm["reviewed"]) if "reviewed" in fm else (src != "auto")
                if not rev:
                    unreviewed_eval += 1
        passed = (
            prof["total_images"] > 0
            and overlaps == 0
            and issues == 0
            and unreviewed_eval == 0
        )
        return {
            "passed": bool(passed),
            "total_images": int(prof["total_images"]),
            "total_boxes": int(prof["total_boxes"]),
            "splits": prof["splits"],
            "session_split_overlaps": overlaps,
            "annotation_issues": issues,
            "hard_negative_frames": hard_neg,
            "unreviewed_eval_frames": unreviewed_eval,
        }

    def _resolve_eval_split_entries(
        self, *, require_thesis_ready: bool = False
    ) -> tuple[str, list[str]]:
        for sp_name in ("test", "val"):
            sp_file = self._split_file_for(sp_name)
            if sp_file.is_file():
                rows = [
                    ln.strip()
                    for ln in sp_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                if rows:
                    return sp_name, rows
        if require_thesis_ready:
            raise ValueError(
                "Thesis evaluation requires non-empty val or test split entries; refusing silent train fallback."
            )
        train_file = self._split_file_for("train")
        if train_file.is_file():
            rows = [
                ln.strip()
                for ln in train_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if rows:
                return "train_fallback", rows
        return "test", []

    def _run_gate_t2(
        self,
        detector: DetectorProtocol,
        meta_frames: dict[str, dict[str, Any]],
        *,
        require_thesis_ready: bool = False,
        photometric: PhotometricPreconditioner | None = None,
        synthetic_low_light_gamma: float | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
        eval_split, rel_entries = self._resolve_eval_split_entries(
            require_thesis_ready=require_thesis_ready
        )
        labels_dir = (
            self.paths.dataset_labels_dir
            if self._uses_configured_active_dataset()
            else self.dataset_dir / "labels"
        )
        det_cfg = getattr(detector, "config", None)
        op_conf = float(getattr(det_cfg, "conf_threshold", 0.25))

        n_classes = len(EXPECTED_CAMPUS_CLASSES)
        bg_idx = n_classes
        confusion = np.zeros((n_classes + 1, n_classes + 1), dtype=np.int64)

        overall_tp = overall_fp = overall_fn = 0
        hard_neg_fp = 0
        t2_photo_frames = 0
        t2_clahe_active = 0
        cond_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {"images": 0, "tp": 0, "fp": 0, "fn": 0}
        )
        preds_by_cls: dict[int, list[tuple[float, int, tuple[float, float, float, float]]]] = (
            defaultdict(list)
        )
        gts_by_cls: dict[int, dict[int, list[tuple[float, float, float, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        cls_tp_fp_fn: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
        latencies_ms: list[float] = []

        for img_idx, rel_img in enumerate(rel_entries):
            img_path = (self.repo_root / rel_img).resolve()
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            fname = img_path.name
            stem = img_path.stem

            fmeta = meta_frames.get(fname) or {}
            cond = str(fmeta.get("condition") or infer_condition_tag(stem))
            if cond == "unspecified":
                cond = "day"
            is_hard_neg = bool(fmeta.get("is_hard_negative", False))

            lbl_file = labels_dir / f"{stem}.txt"
            gt_items: list[tuple[int, tuple[float, float, float, float]]] = []
            if lbl_file.is_file():
                for ln in lbl_file.read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) != 5:
                        continue
                    cid = int(parts[0])
                    xc, yc, bw, bh = (
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                    gbox = (
                        (xc - bw * 0.5) * w,
                        (yc - bh * 0.5) * h,
                        (xc + bw * 0.5) * w,
                        (yc + bh * 0.5) * h,
                    )
                    gt_items.append((cid, gbox))
                    gts_by_cls[cid][img_idx].append(gbox)

            det_input = (
                apply_synthetic_low_light(frame, synthetic_low_light_gamma)
                if synthetic_low_light_gamma is not None
                else frame
            )
            t0 = time.perf_counter()
            if photometric is not None:
                det_input, p_mode = photometric.apply_adaptive_weather(det_input)
                t2_photo_frames += 1
                if p_mode == "low_light_clahe":
                    t2_clahe_active += 1
            all_preds = sorted(
                invoke_detector(detector, det_input, conf_threshold=0.001),
                key=lambda d: d.confidence,
                reverse=True,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            for d in all_preds:
                preds_by_cls[d.class_id].append((d.confidence, img_idx, d.bbox_xyxy))

            # Operating-threshold detections for point P/R/F1 and confusion matrix
            dets = [d for d in all_preds if d.confidence >= op_conf]
            matched_gt_indices: set[int] = set()
            matched_cm_gt: set[int] = set()
            img_tp = img_fp = 0

            for d in dets:
                best_same_iou = 0.0
                best_same_g = -1
                best_any_iou = 0.0
                best_any_g = -1
                for g_i, (g_cid, g_box) in enumerate(gt_items):
                    iou_v = _box_iou_xyxy(d.bbox_xyxy, g_box)
                    if g_i not in matched_gt_indices and g_cid == d.class_id and iou_v > best_same_iou:
                        best_same_iou = iou_v
                        best_same_g = g_i
                    if g_i not in matched_cm_gt and iou_v > best_any_iou:
                        best_any_iou = iou_v
                        best_any_g = g_i

                if best_same_iou >= 0.50 and best_same_g >= 0:
                    matched_gt_indices.add(best_same_g)
                    img_tp += 1
                    cls_tp_fp_fn[d.class_id][0] += 1
                else:
                    img_fp += 1
                    cls_tp_fp_fn[d.class_id][1] += 1

                p_idx = d.class_id if 0 <= d.class_id < n_classes else bg_idx
                if best_any_iou >= 0.45 and best_any_g >= 0:
                    matched_cm_gt.add(best_any_g)
                    gt_cid = gt_items[best_any_g][0]
                    g_row = gt_cid if 0 <= gt_cid < n_classes else bg_idx
                    confusion[g_row, p_idx] += 1
                else:
                    confusion[bg_idx, p_idx] += 1

            img_fn = len(gt_items) - len(matched_gt_indices)
            for g_i, (g_cid, _) in enumerate(gt_items):
                if g_i not in matched_gt_indices:
                    cls_tp_fp_fn[g_cid][2] += 1
                if g_i not in matched_cm_gt:
                    g_row = g_cid if 0 <= g_cid < n_classes else bg_idx
                    confusion[g_row, bg_idx] += 1

            overall_tp += img_tp
            overall_fp += img_fp
            overall_fn += img_fn
            if is_hard_neg or len(gt_items) == 0:
                hard_neg_fp += img_fp

            c_entry = cond_counts[cond]
            c_entry["images"] += 1
            c_entry["tp"] += img_tp
            c_entry["fp"] += img_fp
            c_entry["fn"] += img_fn

        prec, rec, f1 = _compute_prf1(overall_tp, overall_fp, overall_fn)
        gt_classes = {
            cid
            for cid, img_map in gts_by_cls.items()
            if any(boxes for boxes in img_map.values())
        }
        active_classes = sorted(gt_classes | set(preds_by_cls.keys()))
        ap50_list: list[float] = []
        ap50_95_list: list[float] = []
        size_bucket_vals: dict[str, list[float]] = {name: [] for name, _, _ in _SIZE_BUCKETS}
        per_class_rows: list[dict[str, Any]] = []

        for cid in active_classes:
            gt_for_cls = gts_by_cls.get(cid) or {}
            preds_for_cls = preds_by_cls.get(cid, ())
            has_gt_for_cls = cid in gt_classes
            if has_gt_for_cls:
                ap50_raw = _compute_ap_single_class(preds_for_cls, gt_for_cls, 0.50)
                c_ap50 = 0.0 if ap50_raw is None else ap50_raw
                ap_thrs = [
                    _compute_ap_single_class(preds_for_cls, gt_for_cls, float(thr))
                    for thr in np.linspace(0.50, 0.95, 10)
                ]
                c_ap_95 = float(np.mean([0.0 if v is None else v for v in ap_thrs]))
                ap50_list.append(c_ap50)
                ap50_95_list.append(c_ap_95)
                for b_name, a_min, a_max in _SIZE_BUCKETS:
                    b_thrs = [
                        _compute_ap_single_class(
                            preds_for_cls,
                            gt_for_cls,
                            float(thr),
                            area_range=(a_min, a_max),
                        )
                        for thr in np.linspace(0.50, 0.95, 10)
                    ]
                    valid_b = [v for v in b_thrs if v is not None]
                    if valid_b:
                        size_bucket_vals[b_name].append(float(np.mean(valid_b)))
                row_map50: float | None = round(c_ap50, 4)
                row_map50_95: float | None = round(c_ap_95, 4)
            else:
                row_map50 = None
                row_map50_95 = None

            ctp, cfp, cfn = cls_tp_fp_fn[cid]
            cp, cr, cf1 = _compute_prf1(ctp, cfp, cfn)
            per_class_rows.append(
                {
                    "class_id": cid,
                    "precision": cp,
                    "recall": cr,
                    "f1_score": cf1,
                    "map_50": row_map50,
                    "map_50_95": row_map50_95,
                }
            )

        total_gt_boxes = sum(
            len(boxes) for cls_map in gts_by_cls.values() for boxes in cls_map.values()
        )
        empty_gt = len(rel_entries) == 0 or total_gt_boxes == 0
        map_50 = (
            round(float(np.mean(ap50_list)), 4)
            if (ap50_list and not empty_gt)
            else 0.0
        )
        map_50_95 = (
            round(float(np.mean(ap50_95_list)), 4)
            if (ap50_95_list and not empty_gt)
            else 0.0
        )

        by_condition_out: dict[str, dict[str, Any]] = {}
        for cond_name, c_tot in sorted(cond_counts.items()):
            cp, cr, cf1 = _compute_prf1(c_tot["tp"], c_tot["fp"], c_tot["fn"])
            by_condition_out[cond_name] = {
                "images": c_tot["images"],
                "true_positives": c_tot["tp"],
                "false_positives": c_tot["fp"],
                "false_negatives": c_tot["fn"],
                "precision": cp,
                "recall": cr,
                "f1_score": cf1,
            }

        overall_block: dict[str, Any] = {
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "map_50": map_50,
            "map_50_95": map_50_95,
        }
        for b_name, _, _ in _SIZE_BUCKETS:
            vals = size_bucket_vals[b_name]
            overall_block[b_name] = round(float(np.mean(vals)), 4) if vals else None

        mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 1.0
        passed = bool(
            not empty_gt
            and len(rel_entries) > 0
            and map_50 >= self.thresholds.min_map50
        )
        return (
            {
                "passed": passed,
                "skipped": False,
                "empty_gt": empty_gt,
                "total_gt_boxes": int(total_gt_boxes),
                "evaluated_split": eval_split,
                "evaluated_images": len(rel_entries),
                "hard_negative_false_positives": hard_neg_fp,
                "overall": overall_block,
                "by_condition": by_condition_out,
                "confusion_labels": [*[EXPECTED_CAMPUS_CLASSES[i] for i in range(n_classes)], "background"],
                "confusion_matrix": confusion.tolist(),
                "photometric_telemetry": {
                    "synthetic_low_light_gamma": synthetic_low_light_gamma,
                    "clahe_activated_frames": t2_clahe_active,
                    "frames_evaluated": t2_photo_frames,
                },
            },
            per_class_rows,
            mean_lat,
        )

    def _resolve_clip_source(
        self,
        sequence_frames: Sequence[np.ndarray] | None,
        clip_ref: str | None,
        native_fps: float,
    ) -> tuple[Path | None, float]:
        if sequence_frames is not None:
            return None, float(native_fps)
        if clip_ref:
            clip_path = (self.repo_root / clip_ref).resolve()
            if clip_path.is_file():
                with OpenCVVideoSource(
                    clip_path, fallback_fps=native_fps, max_frames=1
                ) as probe:
                    return clip_path, float(probe.fps)
        return None, float(native_fps)

    @staticmethod
    def _iter_sequence_frames(
        sequence_frames: Sequence[np.ndarray] | None,
        clip_path: Path | None,
        native_fps: float,
        *,
        max_frames: int | None = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield `(frame_idx, frame)` lazily in O(1) RAM (`[REQ-018-01]`)."""
        if sequence_frames is not None:
            limit = len(sequence_frames) if max_frames is None else min(len(sequence_frames), int(max_frames))
            for idx in range(limit):
                yield idx, sequence_frames[idx]
            return
        if clip_path is not None and clip_path.is_file():
            with OpenCVVideoSource(
                clip_path, fallback_fps=native_fps, max_frames=max_frames
            ) as src:
                for idx, pkt in enumerate(src):
                    yield idx, pkt.frame

    @staticmethod
    def _evaluate_tracking_stride(
        *,
        stride: int,
        total_frames: int,
        per_frame_tracks: dict[int, list[Any]],
        sequence_gt_tracks: Sequence[
            Sequence[tuple[int, int, tuple[float, float, float, float]]]
        ]
        | None,
    ) -> dict[str, Any]:
        """Compute CLEAR MOTA, IDSW, and global Hungarian trajectory IDF1 for a stride."""
        if sequence_gt_tracks is None:
            return {
                "has_gt": False,
                "mota": None,
                "idf1": None,
                "id_switches": None,
                "gt_tracks": None,
                "gt_detections": 0,
            }

        sub_indices = list(range(0, min(int(total_frames), len(sequence_gt_tracks)), stride))
        tot_gt_obs = sum(len(sequence_gt_tracks[i]) for i in sub_indices)
        if tot_gt_obs == 0:
            return {
                "has_gt": False,
                "mota": None,
                "idf1": None,
                "id_switches": None,
                "gt_tracks": None,
                "gt_detections": 0,
            }

        fp_cnt = fn_cnt = idsw_cnt = 0
        tot_pred_obs = 0
        last_pred_for_gt: dict[int, int] = {}
        cooccur: dict[tuple[int, int], int] = defaultdict(int)
        gt_id_set: set[int] = set()
        pred_id_set: set[int] = set()

        for fi in sub_indices:
            gt_frame = list(sequence_gt_tracks[fi])
            tracks = per_frame_tracks.get(fi, [])
            tot_pred_obs += len(tracks)
            for gt_tid, _, _ in gt_frame:
                gt_id_set.add(int(gt_tid))
            for trk in tracks:
                pred_id_set.add(int(trk.tracker_track_id))

            if gt_frame and tracks:
                gt_boxes = np.asarray([g[2] for g in gt_frame], dtype=np.float64)
                pred_boxes = np.asarray([t.bbox_xyxy for t in tracks], dtype=np.float64)
                iou_mat = compute_iou_matrix(gt_boxes, pred_boxes)
                cost_mat = 1.0 - iou_mat
                for r_idx, (_, g_cls, _) in enumerate(gt_frame):
                    for c_idx, trk in enumerate(tracks):
                        if int(g_cls) != int(trk.class_id):
                            cost_mat[r_idx, c_idx] = np.inf
                matches, unm_gt, unm_pred = match_with_gate(cost_mat, max_cost=0.50)
            else:
                matches = []
                unm_gt = list(range(len(gt_frame)))
                unm_pred = list(range(len(tracks)))

            for g_idx, p_idx in matches:
                gt_tid = int(gt_frame[g_idx][0])
                pred_tid = int(tracks[p_idx].tracker_track_id)
                cooccur[(gt_tid, pred_tid)] += 1
                if gt_tid in last_pred_for_gt and last_pred_for_gt[gt_tid] != pred_tid:
                    idsw_cnt += 1
                last_pred_for_gt[gt_tid] = pred_tid

            fp_cnt += len(unm_pred)
            fn_cnt += len(unm_gt)

        # Global trajectory 1-to-1 Hungarian bipartite assignment (never frame-local)
        gt_ids = sorted(gt_id_set)
        pred_ids = sorted(pred_id_set)
        idtp_cnt = 0
        if gt_ids and pred_ids:
            score_mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
            for r_i, gid in enumerate(gt_ids):
                for c_j, pid in enumerate(pred_ids):
                    score_mat[r_i, c_j] = float(cooccur.get((gid, pid), 0))
            r_ind, c_ind = linear_sum_assignment(-score_mat)
            for r_i, c_j in zip(r_ind.tolist(), c_ind.tolist(), strict=True):
                idtp_cnt += int(score_mat[r_i, c_j])

        idfp_cnt = max(0, tot_pred_obs - idtp_cnt)
        idfn_cnt = max(0, tot_gt_obs - idtp_cnt)
        s_mota = round(compute_mota(fp_cnt, fn_cnt, idsw_cnt, tot_gt_obs), 2)
        s_idf1 = (
            round(compute_idf1(idtp_cnt, idfp_cnt, idfn_cnt), 2)
            if (2 * idtp_cnt + idfp_cnt + idfn_cnt) > 0
            else 0.0
        )
        return {
            "has_gt": True,
            "mota": s_mota,
            "idf1": s_idf1,
            "id_switches": idsw_cnt,
            "gt_tracks": len(gt_id_set),
            "gt_detections": int(tot_gt_obs),
        }

    def _run_gate_t3_and_t4(
        self,
        *,
        detector: DetectorProtocol,
        camera_id: int,
        sequence_frames: Sequence[np.ndarray] | None,
        clip_path: Path | None,
        native_fps: float,
        max_frames: int | None = None,
        sequence_gt_tracks: Sequence[
            Sequence[tuple[int, int, tuple[float, float, float, float]]]
        ]
        | None,
        expected_counts: dict[tuple[int, str], int] | None,
        photometric: PhotometricPreconditioner | None = None,
        roi_polygon_norm: Sequence[tuple[float, float]] = (),
        min_box_area_px: float = 0.0,
        max_aspect_ratio: float = 0.0,
        anchor_mode: str | None = None,
        hysteresis_px: float | None = None,
        confirm_frames: int | None = None,
        run_stride2: bool = True,
        warmup_frames: int = 0,
        synthetic_low_light_gamma: float | None = None,
        capture_gpu_telemetry: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            line_rows = repo.list_active_counting_lines(camera_id)
            line_specs = [
                counting_line_row_to_spec(
                    r,
                    repo_root=self.repo_root,
                    anchor_mode=anchor_mode,
                    hysteresis_px=hysteresis_px,
                    confirm_frames=confirm_frames,
                )
                for r in line_rows
            ]

        first_line = line_specs[0] if line_specs else None
        resolved_line_params = {
            "anchor_mode": str(
                anchor_mode
                if anchor_mode is not None
                else (first_line.anchor_mode if first_line is not None else "bottom_center")
            ),
            "hysteresis_px": float(
                hysteresis_px
                if hysteresis_px is not None
                else (first_line.hysteresis_px if first_line is not None else 12.0)
            ),
            "confirm_frames": int(
                confirm_frames
                if confirm_frames is not None
                else (first_line.confirm_frames if first_line is not None else 2)
            ),
        }

        has_source = (
            (sequence_frames is not None and len(sequence_frames) > 0)
            or (clip_path is not None and clip_path.is_file())
        )
        empty_photo_tel = {
            "synthetic_low_light_gamma": synthetic_low_light_gamma,
            "clahe_activated_frames": 0,
            "frames_evaluated": 0,
        }
        if not has_source:
            return (
                {
                    "passed": False,
                    "has_gt": False,
                    "frames_evaluated": 0,
                    "warmup_frames": 0,
                    "mota": None,
                    "idf1": None,
                    "id_switches": None,
                    "gt_tracks": None,
                    "gt_detections": 0,
                    "id_switch_rate": None,
                    "avg_fps": None,
                    "latency_ms": None,
                    "latency_p50_ms": None,
                    "latency_p95_ms": None,
                    "latency_p99_ms": None,
                    "stage_latencies_ms": {},
                    "gpu_telemetry": None,
                    "photometric_telemetry": empty_photo_tel,
                    "fps_stress": [],
                },
                {
                    "passed": False,
                    "counting_accuracy_pct": None,
                    "aggregate_counting_accuracy_pct": None,
                    "zero_gt_false_positives": {},
                    "zero_gt_false_positive_total": 0,
                    "system_counts": {},
                    "line_params": resolved_line_params,
                },
                [],
            )

        det_cfg = getattr(detector, "config", None)
        base_conf = float(getattr(det_cfg, "conf_threshold", 0.25))

        fps_stress_results: list[dict[str, Any]] = []
        stride1_counts: dict[tuple[int, str], int] = defaultdict(int)
        stride2_counts: dict[tuple[int, str], int] = defaultdict(int)
        stride1_latencies_ms: list[float] = []
        stage_samples: dict[str, list[float]] = {
            "decode": [],
            "detect": [],
            "track": [],
            "count": [],
            "store": [],
        }
        total_frames_s1 = 0
        photo_frames_s1 = 0
        clahe_active_s1 = 0
        executed_warmup = 0
        gpu_telemetry: dict[str, Any] | None = None
        stride1_eval: dict[str, Any] = {
            "has_gt": False,
            "mota": None,
            "idf1": None,
            "id_switches": None,
            "gt_tracks": None,
            "gt_detections": 0,
        }

        strides = (1, 2) if run_stride2 else (1,)
        for stride in strides:
            sim_fps = max(1.0, native_fps / stride)
            tracker = ByteTrackerWrapper.from_camera_fps(native_fps=sim_fps)
            low_thresh = float(getattr(tracker.config, "track_low_thresh", base_conf))
            stage2_conf = min(base_conf, low_thresh)
            counter = VirtualLineCounter(line_specs, min_track_frames=2)

            # Warmup detector on first frame before timed stride=1 loop (`[REQ-018.1-05]`)
            if stride == 1 and warmup_frames > 0:
                first_pair = next(
                    self._iter_sequence_frames(
                        sequence_frames, clip_path, native_fps, max_frames=1
                    ),
                    None,
                )
                if first_pair is not None:
                    warm_frm = first_pair[1]
                    if synthetic_low_light_gamma is not None:
                        warm_frm = apply_synthetic_low_light(warm_frm, synthetic_low_light_gamma)
                    if photometric is not None:
                        warm_frm = photometric.apply(warm_frm)
                    for _ in range(int(warmup_frames)):
                        invoke_detector(detector, warm_frm, conf_threshold=stage2_conf)
                        _cuda_sync_if_loaded()
                        executed_warmup += 1

            per_frame_tracks: dict[int, list[Any]] = {}
            stream_total = 0
            nvml_ctx = (
                _hardware_mod.NvmlTelemetrySampler()
                if (stride == 1 and capture_gpu_telemetry)
                else contextlib.nullcontext(None)
            )
            with nvml_ctx as nvml_sampler:
                frame_iter = iter(
                    self._iter_sequence_frames(
                        sequence_frames, clip_path, native_fps, max_frames=max_frames
                    )
                )
                while True:
                    t_dec0 = time.perf_counter()
                    try:
                        frame_idx, frm = next(frame_iter)
                    except StopIteration:
                        break
                    t_dec1 = time.perf_counter()

                    stream_total = frame_idx + 1
                    if frame_idx % stride != 0:
                        continue

                    # Apply explicit opt-in synthetic darkening outside detector timing
                    pre_frm = (
                        apply_synthetic_low_light(frm, synthetic_low_light_gamma)
                        if synthetic_low_light_gamma is not None
                        else frm
                    )
                    h, w = pre_frm.shape[:2]

                    t_det0 = time.perf_counter()
                    if photometric is not None:
                        det_input, photo_mode = photometric.apply_adaptive_weather(pre_frm)
                        if stride == 1:
                            photo_frames_s1 += 1
                            if photo_mode == "low_light_clahe":
                                clahe_active_s1 += 1
                    else:
                        det_input = pre_frm
                    raw_dets = invoke_detector(detector, det_input, conf_threshold=stage2_conf)
                    if roi_polygon_norm or min_box_area_px > 0.0 or max_aspect_ratio > 0.0:
                        dets = filter_detections_by_roi_and_geometry(
                            raw_dets,
                            frame_size=(w, h),
                            roi_polygon_norm=roi_polygon_norm,
                            min_box_area_px=min_box_area_px,
                            max_aspect_ratio=max_aspect_ratio,
                        )
                    else:
                        dets = raw_dets
                    _cuda_sync_if_loaded()
                    t_det1 = time.perf_counter()

                    tracks = tracker.update(
                        dets,
                        frame_index=frame_idx,
                        video_time_s=frame_idx / max(1.0, native_fps),
                    )
                    per_frame_tracks[frame_idx] = tracks
                    t_trk1 = time.perf_counter()

                    crossings = counter.update(
                        tracks,
                        frame_index=frame_idx,
                        video_time_s=frame_idx / max(1.0, native_fps),
                        frame_size=(w, h),
                    )
                    t_cnt1 = time.perf_counter()

                    target_bucket = stride1_counts if stride == 1 else stride2_counts
                    for ev in crossings:
                        target_bucket[(ev.class_id, ev.direction)] += 1
                    t_sto1 = time.perf_counter()

                    if stride == 1:
                        dec_ms = (t_dec1 - t_dec0) * 1000.0
                        det_ms = (t_det1 - t_det0) * 1000.0
                        trk_ms = (t_trk1 - t_det1) * 1000.0
                        cnt_ms = (t_cnt1 - t_trk1) * 1000.0
                        sto_ms = (t_sto1 - t_cnt1) * 1000.0
                        stage_samples["decode"].append(dec_ms)
                        stage_samples["detect"].append(det_ms)
                        stage_samples["track"].append(trk_ms)
                        stage_samples["count"].append(cnt_ms)
                        stage_samples["store"].append(sto_ms)
                        stride1_latencies_ms.append(dec_ms + det_ms + trk_ms + cnt_ms + sto_ms)
                        if nvml_sampler is not None and (
                            len(stride1_latencies_ms) == 1
                            or len(stride1_latencies_ms) % 5 == 0
                        ):
                            nvml_sampler.sample()

                if stride == 1 and nvml_sampler is not None:
                    gpu_telemetry = nvml_sampler.summarize()

            if stride == 1:
                total_frames_s1 = stream_total

            eval_res = self._evaluate_tracking_stride(
                stride=stride,
                total_frames=stream_total,
                per_frame_tracks=per_frame_tracks,
                sequence_gt_tracks=sequence_gt_tracks,
            )
            if stride == 1:
                stride1_eval = eval_res

            fps_stress_results.append(
                {
                    "simulated_fps": round(sim_fps, 2),
                    "stride": stride,
                    "track_buffer": tracker.config.track_buffer,
                    "mota": eval_res["mota"],
                    "idf1": eval_res["idf1"],
                    "id_switches": eval_res["id_switches"],
                }
            )

        photo_tel_s1 = {
            "synthetic_low_light_gamma": synthetic_low_light_gamma,
            "clahe_activated_frames": clahe_active_s1,
            "frames_evaluated": photo_frames_s1,
        }
        if not stride1_latencies_ms:
            return (
                {
                    "passed": False,
                    "has_gt": False,
                    "frames_evaluated": 0,
                    "warmup_frames": executed_warmup,
                    "mota": None,
                    "idf1": None,
                    "id_switches": None,
                    "gt_tracks": None,
                    "gt_detections": 0,
                    "id_switch_rate": None,
                    "avg_fps": None,
                    "latency_ms": None,
                    "latency_p50_ms": None,
                    "latency_p95_ms": None,
                    "latency_p99_ms": None,
                    "stage_latencies_ms": {},
                    "gpu_telemetry": gpu_telemetry,
                    "photometric_telemetry": photo_tel_s1,
                    "fps_stress": fps_stress_results,
                },
                {
                    "passed": False,
                    "counting_accuracy_pct": None,
                    "aggregate_counting_accuracy_pct": None,
                    "zero_gt_false_positives": {},
                    "zero_gt_false_positive_total": 0,
                    "system_counts": {},
                    "line_params": resolved_line_params,
                },
                [],
            )

        total_s = max(1e-6, sum(stride1_latencies_ms) / 1000.0)
        avg_fps = round(len(stride1_latencies_ms) / total_s, 2)
        lat_ms = round(float(np.mean(stride1_latencies_ms)), 2)
        lat_p50 = round(float(np.percentile(stride1_latencies_ms, 50)), 2)
        lat_p95 = round(float(np.percentile(stride1_latencies_ms, 95)), 2)
        lat_p99 = round(float(np.percentile(stride1_latencies_ms, 99)), 2)
        stage_latencies_summary = {
            stage_name: _summarize_stage_ms(samples)
            for stage_name, samples in stage_samples.items()
        }

        has_tracking_gt = bool(stride1_eval["has_gt"])
        if has_tracking_gt:
            n_gt_tracks: int | None = int(stride1_eval["gt_tracks"])
            idsw_total: int | None = int(stride1_eval["id_switches"])
            idsw_rate: float | None = (
                round(compute_id_switch_rate(idsw_total, n_gt_tracks), 2)
                if n_gt_tracks > 0
                else 0.0
            )
            mota_val: float | None = float(stride1_eval["mota"])
            idf1_val: float | None = float(stride1_eval["idf1"])
        else:
            n_gt_tracks = None
            idsw_total = None
            idsw_rate = None
            mota_val = None
            idf1_val = None
        n_gt_detections = int(stride1_eval.get("gt_detections", 0))

        count_rows: list[dict[str, Any]] = []
        stride_consistency_pct: float | None = None
        agg_counting_acc: float | None = None
        zero_gt_fps: dict[str, int] = {}
        zero_gt_fp_total = 0
        total_gt_crossings = 0
        total_sys_crossings = sum(stride1_counts.values())

        if expected_counts:
            norm_expected_counts: dict[tuple[int, str], int] = {}
            for raw_k, raw_v in expected_counts.items():
                nk = (int(raw_k[0]), str(raw_k[1]).strip().upper())
                norm_expected_counts[nk] = norm_expected_counts.get(nk, 0) + max(0, int(raw_v))

            cnt_summary = compute_aggregate_counting_metrics(norm_expected_counts, stride1_counts)
            counting_acc: float | None = (
                cnt_summary["macro_accuracy_pct"]
                if cnt_summary["macro_accuracy_pct"] is not None
                else 0.0
            )
            agg_counting_acc = cnt_summary["aggregate_accuracy_pct"]
            zero_gt_fps = cnt_summary["zero_gt_false_positives"]
            zero_gt_fp_total = int(cnt_summary["zero_gt_false_positive_total"])
            total_gt_crossings = int(cnt_summary["total_gt_crossings"])
            total_sys_crossings = int(cnt_summary["total_system_crossings"])

            all_count_keys = sorted(set(norm_expected_counts.keys()) | set(stride1_counts.keys()))
            for cid, direction in all_count_keys:
                gt_val = int(norm_expected_counts.get((cid, direction), 0))
                sys_val = int(stride1_counts.get((cid, direction), 0))
                if (cid, direction) in norm_expected_counts or sys_val > 0:
                    count_rows.append(
                        {
                            "class_id": int(cid),
                            "direction": str(direction),
                            "manual_ground_truth_count": gt_val,
                            "system_output_count": sys_val,
                        }
                    )
            t4_passed = bool(
                cnt_summary["macro_accuracy_pct"] is not None
                and counting_acc is not None
                and counting_acc >= self.thresholds.min_counting_accuracy_pct
                and (
                    agg_counting_acc is None
                    or agg_counting_acc >= self.thresholds.min_counting_accuracy_pct
                )
            )
        else:
            if run_stride2:
                all_keys = set(stride1_counts.keys()) | set(stride2_counts.keys())
                if all_keys:
                    diffs = sum(
                        abs(stride1_counts.get(k, 0) - stride2_counts.get(k, 0))
                        for k in all_keys
                    )
                    denom = max(1, sum(stride1_counts.values()))
                    stride_consistency_pct = round(
                        max(0.0, (1.0 - diffs / float(denom)) * 100.0), 2
                    )
            counting_acc = None
            # Gate T4 certification requires ground-truth expected_counts
            t4_passed = False

        t3_passed = bool(
            has_tracking_gt
            and mota_val is not None
            and idf1_val is not None
            and idsw_rate is not None
            and avg_fps >= self.thresholds.min_live_fps
            and mota_val >= self.thresholds.min_mota
            and idf1_val >= self.thresholds.min_idf1
            and idsw_rate <= self.thresholds.max_id_switch_rate
        )

        return (
            {
                "passed": t3_passed,
                "has_gt": has_tracking_gt,
                "frames_evaluated": int(total_frames_s1),
                "warmup_frames": executed_warmup,
                "mota": mota_val,
                "idf1": idf1_val,
                "id_switches": idsw_total,
                "gt_tracks": n_gt_tracks,
                "gt_detections": n_gt_detections,
                "id_switch_rate": idsw_rate,
                "avg_fps": avg_fps,
                "latency_ms": lat_ms,
                "latency_p50_ms": lat_p50,
                "latency_p95_ms": lat_p95,
                "latency_p99_ms": lat_p99,
                "stage_latencies_ms": stage_latencies_summary,
                "gpu_telemetry": gpu_telemetry,
                "photometric_telemetry": photo_tel_s1,
                "fps_stress": fps_stress_results,
            },
            {
                "passed": t4_passed,
                "counting_accuracy_pct": counting_acc,
                "aggregate_counting_accuracy_pct": agg_counting_acc,
                "total_gt_crossings": total_gt_crossings,
                "total_system_crossings": total_sys_crossings,
                "zero_gt_false_positives": zero_gt_fps,
                "zero_gt_false_positive_total": zero_gt_fp_total,
                "stride_consistency_pct": stride_consistency_pct,
                "system_counts": {
                    f"{EXPECTED_CAMPUS_CLASSES.get(cid, cid)}:{d}": cnt
                    for (cid, d), cnt in sorted(stride1_counts.items())
                },
                "line_params": resolved_line_params,
            },
            count_rows,
        )

    def run_all_gates(
        self,
        *,
        detector: DetectorProtocol,
        detector_model_id: int,
        tracker_model_id: int | None,
        camera_id: int,
        sequence_frames: Sequence[np.ndarray] | None = None,
        sequence_gt_tracks: Sequence[
            Sequence[tuple[int, int, tuple[float, float, float, float]]]
        ]
        | None = None,
        expected_counts: dict[tuple[int, str], int] | None = None,
        clip_ref: str | None = None,
        native_fps: float = 25.0,
        max_frames: int | None = None,
        experiment_code: str | None = None,
        gpu_name: str | None = None,
        photometric: PhotometricPreconditioner | None = None,
        roi_polygon_norm: Sequence[tuple[float, float]] = (),
        min_box_area_px: float = 0.0,
        max_aspect_ratio: float = 0.0,
        anchor_mode: str | None = None,
        hysteresis_px: float | None = None,
        confirm_frames: int | None = None,
        require_thesis_ready: bool = False,
        allow_legacy_v1: bool = False,
        runtime_backend: str = "pytorch",
        config_hash: str | None = None,
        run_t2: bool | None = None,
        run_stride2: bool | None = None,
        warmup_frames: int | None = None,
        synthetic_low_light_gamma: float | None = None,
        capture_gpu_telemetry: bool | None = None,
    ) -> dict[str, Any]:
        """Run Gates `T1..T4`, persist Domain 3 audit records, and stamp certification."""
        eff_gamma = validate_synthetic_low_light_gamma(synthetic_low_light_gamma)

        norm_clip: str | None = None
        if clip_ref:
            raw_clip = str(clip_ref).strip().replace("\\", "/")
            if not raw_clip.startswith("/") and ":" not in raw_clip:
                norm_clip = raw_clip

        eff_exp_code = str(experiment_code or ("E3" if norm_clip else "E1")).strip().upper()
        if eff_exp_code not in {"E1", "E2", "E3", "E4"}:
            eff_exp_code = "E3" if norm_clip else "E1"

        eff_run_t2 = (eff_exp_code != "E4") if run_t2 is None else bool(run_t2)
        eff_run_stride2 = (eff_exp_code != "E4") if run_stride2 is None else bool(run_stride2)
        eff_warmup = (
            (1 if eff_exp_code == "E4" else 0)
            if warmup_frames is None
            else max(0, int(warmup_frames))
        )
        eff_gpu_tel = (
            (eff_exp_code == "E4")
            if capture_gpu_telemetry is None
            else bool(capture_gpu_telemetry)
        )

        if self.dataset_yaml_rel is not None:
            rel_yaml = self.dataset_yaml_rel
        elif self._uses_configured_active_dataset():
            rel_yaml = self.paths.dataset_yaml_rel
        else:
            rel_yaml = f"{self.dataset_rel_dir}/data.yaml"

        expected_frozen_sha: str | None = None
        if eff_run_t2:
            if (self.repo_root / rel_yaml).is_file():
                with session_scope(self.session_factory) as session:
                    ds_chk = AnalyticsRepository(session).get_or_create_dataset_by_yaml(rel_yaml)
                    if ds_chk.status == "frozen":
                        if not ds_chk.manifest_sha256:
                            raise ValueError("Frozen dataset is missing manifest_sha256.")
                        expected_frozen_sha = str(ds_chk.manifest_sha256)
                    elif require_thesis_ready:
                        raise ValueError("Thesis Gate evaluation requires a frozen dataset.")

            if expected_frozen_sha is not None or (self.dataset_dir / "freeze_manifest.json").is_file():
                verify_dataset_manifest(
                    self.dataset_dir,
                    expected_sha256=expected_frozen_sha,
                    repo_root=self.repo_root,
                    require_thesis_grade=bool(require_thesis_ready),
                    allow_legacy_v1=bool(allow_legacy_v1),
                )
            elif require_thesis_ready:
                raise ValueError("Thesis Gate evaluation requires a verified frozen manifest.")

        if eff_run_t2:
            meta_frames = self._load_annotations_meta()
            gate_t1 = self._run_gate_t1(meta_frames)
            gate_t2, per_class_rows, det_lat_ms = self._run_gate_t2(
                detector,
                meta_frames,
                require_thesis_ready=require_thesis_ready,
                photometric=photometric,
                synthetic_low_light_gamma=eff_gamma,
            )
        else:
            gate_t1 = {
                "passed": False,
                "skipped": True,
                "total_images": 0,
                "session_split_overlaps": 0,
                "annotation_issues": 0,
                "hard_negative_frames": 0,
            }
            gate_t2 = {
                "passed": False,
                "skipped": True,
                "empty_gt": False,
                "total_gt_boxes": 0,
                "evaluated_split": None,
                "evaluated_images": 0,
                "hard_negative_false_positives": 0,
                "overall": {
                    "precision": None,
                    "recall": None,
                    "f1_score": None,
                    "map_50": None,
                    "map_50_95": None,
                    "ap_small": None,
                    "ap_medium": None,
                    "ap_large": None,
                },
                "by_condition": {},
                "confusion_labels": [],
                "confusion_matrix": [],
                "photometric_telemetry": {
                    "synthetic_low_light_gamma": eff_gamma,
                    "clahe_activated_frames": 0,
                    "frames_evaluated": 0,
                },
            }
            per_class_rows = []
            det_lat_ms = 0.0

        clip_path, eff_fps = self._resolve_clip_source(
            sequence_frames, clip_ref, native_fps
        )
        gate_t3, gate_t4, count_rows = self._run_gate_t3_and_t4(
            detector=detector,
            camera_id=camera_id,
            sequence_frames=sequence_frames,
            clip_path=clip_path,
            native_fps=eff_fps,
            max_frames=max_frames,
            sequence_gt_tracks=sequence_gt_tracks,
            expected_counts=expected_counts,
            photometric=photometric,
            roi_polygon_norm=roi_polygon_norm,
            min_box_area_px=min_box_area_px,
            max_aspect_ratio=max_aspect_ratio,
            anchor_mode=anchor_mode,
            hysteresis_px=hysteresis_px,
            confirm_frames=confirm_frames,
            run_stride2=eff_run_stride2,
            warmup_frames=eff_warmup,
            synthetic_low_light_gamma=eff_gamma,
            capture_gpu_telemetry=eff_gpu_tel,
        )

        overall_passed = bool(
            gate_t1["passed"]
            and gate_t2["passed"]
            and gate_t3["passed"]
            and gate_t4["passed"]
        )

        host_hw = detect_host_hardware()
        eff_gpu = str(gpu_name).strip() if gpu_name else host_hw.gpu_name

        with session_scope(self.session_factory) as session:
            os_label = host_hw.os_name or f"{platform.system()} {platform.release()}".strip()
            torch_ver: str | None = None
            try:
                import torch as _torch  # noqa: PLC0415

                torch_ver = str(getattr(_torch, "__version__", "") or "") or None
            except Exception:
                torch_ver = None
            repo = AnalyticsRepository(session)
            hw = repo.get_or_create_hardware_config(
                gpu=eff_gpu,
                cpu=host_hw.cpu_name,
                ram_gb=int(round(host_hw.ram_installed_gb)) if host_hw.ram_installed_gb else None,
                os=os_label,
                cuda_version=host_hw.cuda_version,
                pytorch_version=torch_ver,
                opencv_version=cv2.__version__,
            )

            ds_id: int | None = None
            if eff_run_t2 and (self.repo_root / rel_yaml).is_file():
                ds = repo.get_or_create_dataset_by_yaml(rel_yaml)
                ds_id = int(ds.dataset_id)
            elif not eff_run_t2 and norm_clip is None and (self.repo_root / rel_yaml).is_file():
                ds = repo.get_or_create_dataset_by_yaml(rel_yaml)
                ds_id = int(ds.dataset_id)

            raw_split = gate_t2.get("evaluated_split")
            persist_split = (
                raw_split
                if raw_split in {"val", "test"}
                else ("clip" if norm_clip else None)
            )
            size_buckets = {
                k: gate_t2["overall"][k]
                for k in ("ap_small", "ap_medium", "ap_large")
                if gate_t2["overall"].get(k) is not None
            }
            frames_eval_count = int(gate_t3.get("frames_evaluated", 0))
            line_params = gate_t4.get("line_params") or {}
            det_cfg_obj = getattr(detector, "config", None)
            hash_basis: dict[str, Any] = {
                "experiment_code": eff_exp_code,
                "detector_model_id": int(detector_model_id),
                "tracker_model_id": int(tracker_model_id) if tracker_model_id is not None else None,
                "dataset_rel_dir": self.dataset_rel_dir if eff_run_t2 else None,
                "evaluated_split": gate_t2.get("evaluated_split"),
                "clip_ref": norm_clip,
                "native_fps": round(float(eff_fps), 3),
                "max_frames": int(max_frames) if max_frames is not None else None,
                "runtime_backend": str(runtime_backend or "pytorch"),
                "anchor_mode": line_params.get("anchor_mode"),
                "hysteresis_px": line_params.get("hysteresis_px"),
                "confirm_frames": line_params.get("confirm_frames"),
                "photometric_enabled": bool(
                    photometric is not None and photometric.enable_low_light_clahe
                ),
                "clahe_luma_threshold": (
                    float(photometric.clahe_luma_threshold)
                    if photometric is not None
                    else None
                ),
                "synthetic_low_light_gamma": eff_gamma,
                "run_t2": eff_run_t2,
                "run_stride2": eff_run_stride2,
                "roi_polygon_points": len(roi_polygon_norm),
                "min_box_area_px": float(min_box_area_px),
                "max_aspect_ratio": float(max_aspect_ratio),
                "conf_threshold": (
                    float(getattr(det_cfg_obj, "conf_threshold", 0.25))
                    if det_cfg_obj is not None
                    else None
                ),
                "iou_threshold": (
                    float(getattr(det_cfg_obj, "iou_threshold", 0.45))
                    if det_cfg_obj is not None
                    else None
                ),
                "imgsz": (
                    int(getattr(det_cfg_obj, "imgsz", 640))
                    if det_cfg_obj is not None
                    else None
                ),
            }
            resolved_config_hash = (
                str(config_hash).strip()[:64]
                if config_hash and str(config_hash).strip()
                else hashlib.sha256(
                    json.dumps(hash_basis, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
            )
            t2_photo = gate_t2.get("photometric_telemetry") or {}
            t3_photo = gate_t3.get("photometric_telemetry") or {}
            total_clahe_active = int(t2_photo.get("clahe_activated_frames", 0)) + int(
                t3_photo.get("clahe_activated_frames", 0)
            )
            total_photo_frames = int(t2_photo.get("frames_evaluated", 0)) + int(
                t3_photo.get("frames_evaluated", 0)
            )
            eval_params_payload: dict[str, Any] = dict(hash_basis)
            if gate_t3.get("has_gt"):
                eval_params_payload["tracking_denominators"] = {
                    "mota_denominator": "gt_detections",
                    "mota_gt_detections": int(gate_t3.get("gt_detections", 0)),
                    "idsw_denominator": "gt_tracks",
                    "gt_tracks": gate_t3.get("gt_tracks"),
                }
            if expected_counts:
                eval_params_payload["counting_summary"] = {
                    "macro_accuracy_pct": gate_t4.get("counting_accuracy_pct"),
                    "aggregate_accuracy_pct": gate_t4.get("aggregate_counting_accuracy_pct"),
                    "total_gt_crossings": gate_t4.get("total_gt_crossings", 0),
                    "total_system_crossings": gate_t4.get("total_system_crossings", 0),
                    "zero_gt_false_positives": gate_t4.get("zero_gt_false_positives", {}),
                    "zero_gt_false_positive_total": gate_t4.get(
                        "zero_gt_false_positive_total", 0
                    ),
                }
            eval_params_payload["telemetry"] = {
                "warmup_frames": int(gate_t3.get("warmup_frames", 0)),
                "stage_latencies_ms": gate_t3.get("stage_latencies_ms") or {},
                "gpu_telemetry": gate_t3.get("gpu_telemetry"),
                "clahe_activated_frames": total_clahe_active,
                "photometric_frames_evaluated": total_photo_frames,
            }

            eff_latency_ms = (
                gate_t3["latency_ms"]
                if frames_eval_count > 0
                else (
                    round(det_lat_ms, 2)
                    if int(gate_t2.get("evaluated_images", 0)) > 0
                    else None
                )
            )
            cm_payload = (
                {
                    "labels": gate_t2.get("confusion_labels", []),
                    "matrix": gate_t2.get("confusion_matrix", []),
                }
                if eff_run_t2
                else None
            )
            ev_run = repo.record_evaluation_run(
                experiment_code=eff_exp_code,
                dataset_id=ds_id,
                split_name=persist_split,
                clip_ref=norm_clip if norm_clip else ("eval/synthetic_gate.mp4" if ds_id is None else None),
                detector_model_id=int(detector_model_id),
                tracker_model_id=int(tracker_model_id) if tracker_model_id is not None else None,
                config_id=hw.config_id,
                precision=gate_t2["overall"]["precision"],
                recall=gate_t2["overall"]["recall"],
                f1_score=gate_t2["overall"]["f1_score"],
                map_50=gate_t2["overall"]["map_50"],
                map_50_95=gate_t2["overall"]["map_50_95"],
                mota=gate_t3["mota"],
                idf1=gate_t3["idf1"],
                id_switches=gate_t3["id_switches"],
                gt_tracks=gate_t3["gt_tracks"],
                id_switch_rate=gate_t3["id_switch_rate"],
                avg_fps=gate_t3["avg_fps"],
                latency_ms=eff_latency_ms,
                latency_p50_ms=gate_t3.get("latency_p50_ms"),
                latency_p95_ms=gate_t3.get("latency_p95_ms"),
                latency_p99_ms=gate_t3.get("latency_p99_ms"),
                eval_params_json=eval_params_payload,
                size_bucket_metrics_json=size_buckets or None,
                per_condition_metrics_json=(gate_t2.get("by_condition") or None) if eff_run_t2 else None,
                confusion_matrix_json=cm_payload,
                config_hash=resolved_config_hash,
            )
            eval_run_id = int(ev_run.run_id)
            repo.add_evaluation_class_metrics(eval_run_id, per_class_rows)
            repo.add_count_validations(eval_run_id, count_rows)

            is_full_4gate_run = bool(
                not gate_t2.get("skipped", False)
                and not gate_t2.get("empty_gt", True)
                and gate_t3.get("has_gt", False)
                and bool(expected_counts)
            )
            existing_model = repo.get_model_version(int(detector_model_id))
            prior_certified = bool(
                ((existing_model.config or {}) if existing_model is not None else {}).get(
                    "gate_certified", False
                )
            )
            next_certified = (
                overall_passed
                if is_full_4gate_run
                else bool(prior_certified or overall_passed)
            )
            repo.update_model_config(
                int(detector_model_id),
                {
                    "half": False,
                    "gate_certified": next_certified,
                    "last_gate_eval": {
                        "run_id": eval_run_id,
                        "experiment_code": eff_exp_code,
                        "full_4gate_run": is_full_4gate_run,
                        "overall_passed": overall_passed,
                        "map_50": gate_t2["overall"]["map_50"],
                        "mota": gate_t3["mota"],
                        "idf1": gate_t3["idf1"],
                        "counting_accuracy_pct": gate_t4["counting_accuracy_pct"],
                        "config_hash": resolved_config_hash,
                    },
                },
            )

        gate_t4["evaluation_run_id"] = eval_run_id
        return {
            "overall_passed": overall_passed,
            "detector_model_id": int(detector_model_id),
            "evaluation_run_id": eval_run_id,
            "config_hash": resolved_config_hash,
            "eval_params": eval_params_payload,
            "gate_t1": gate_t1,
            "gate_t2": gate_t2,
            "gate_t3": gate_t3,
            "gate_t4": gate_t4,
        }
