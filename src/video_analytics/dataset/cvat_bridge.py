"""CPU-only CVAT bundle bridge, offline COCO/SAHI pre-labeling, 4-gate ZIP validator & QA (`[REQ-MLC-03]`).

Implements ADR-0003 & SPEC-005 Section 5:
  * Ultralytics YOLO Detection 1.0 & MOT 1.1 bundle export (ZIP).
  * Strictly blocks COCO / SAHI pre-labeling when `split_purpose == 'test'`.
  * Offline tiled SAHI slicing + NMS fusion for `train`/`val` distant objects.
  * 4 inbound CVAT ZIP gates: Zip-Slip/safety, class mapping, geometry bounds / <4px quarantine,
    task frame membership + verified empty `.txt` negative frame rule.
  * Exact Hungarian (`linear_sum_assignment`) pre-label QA metrics & 10-15% double-annotation IAA
    (`iaa_f1_50` and 7-class Cohen's kappa).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence
import zipfile

import cv2
import numpy as np
import yaml

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES, ConfigValidationError
from video_analytics.common.math_utils import compute_iou_matrix, linear_sum_assignment
from video_analytics.dataset.curation import build_class_id_remap
from video_analytics.detection.yolo_detector import Detection, DetectorProtocol, invoke_detector

_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
_SAFE_ZIP_EXTS = frozenset({".txt", ".yaml", ".yml", ".ini", ".names", ".data", ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".json"})
_BOUND_EPS = 1e-4


@dataclass(frozen=True)
class YoloBox:
    """Normalized YOLO bounding box `[cls, cx, cy, w, h]`."""

    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_xyxy_norm(self) -> tuple[float, float, float, float]:
        hw = self.w / 2.0
        hh = self.h / 2.0
        return (self.cx - hw, self.cy - hh, self.cx + hw, self.cy + hh)

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


def _nms_class_aware(boxes: list[Detection], iou_thresh: float = 0.55) -> list[Detection]:
    """Class-aware greedy NMS merging tiled SAHI + full-frame detections."""
    if len(boxes) <= 1:
        return list(boxes)
    ordered = sorted(boxes, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        c_arr = np.asarray([cand.bbox_xyxy], dtype=np.float64)
        duplicate = False
        for k in kept:
            if k.class_id != cand.class_id:
                continue
            iou = float(compute_iou_matrix(c_arr, np.asarray([k.bbox_xyxy], dtype=np.float64))[0, 0])
            if iou >= iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _tile_windows(width: int, height: int, tile_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    if tile_size <= 0 or (width <= tile_size and height <= tile_size):
        return [(0, 0, width, height)]
    stride = max(64, int(round(tile_size * (1.0 - max(0.0, min(0.75, overlap))))))
    xs = list(range(0, max(1, width - tile_size + 1), stride))
    ys = list(range(0, max(1, height - tile_size + 1), stride))
    if xs[-1] + tile_size < width:
        xs.append(max(0, width - tile_size))
    if ys[-1] + tile_size < height:
        ys.append(max(0, height - tile_size))
    windows: list[tuple[int, int, int, int]] = []
    for y1 in ys:
        y2 = min(height, y1 + tile_size)
        for x1 in xs:
            x2 = min(width, x1 + tile_size)
            windows.append((x1, y1, x2, y2))
    return windows


def _det_to_yolo_line(det: Detection, width: int, height: int) -> str | None:
    x1, y1, x2, y2 = det.bbox_xyxy
    x1c = max(0.0, min(float(width), float(x1)))
    x2c = max(0.0, min(float(width), float(x2)))
    y1c = max(0.0, min(float(height), float(y1)))
    y2c = max(0.0, min(float(height), float(y2)))
    bw = x2c - x1c
    bh = y2c - y1c
    if bw <= 1.0 or bh <= 1.0:
        return None
    cx = (x1c + x2c) / (2.0 * width)
    cy = (y1c + y2c) / (2.0 * height)
    nw = bw / width
    nh = bh / height
    cls_id = int(det.class_id)
    if cls_id not in EXPECTED_CAMPUS_CLASSES:
        return None
    return YoloBox(cls_id, cx, cy, nw, nh).to_yolo_line()


def prelabel_task_frames(
    *,
    frames_dir: Path,
    snapshot_dir: Path,
    detector: DetectorProtocol,
    split_purpose: str,
    use_sahi: bool = False,
    sahi_tile_size: int = 640,
    sahi_overlap: float = 0.2,
    conf_threshold: float = 0.25,
) -> dict[str, Any]:
    """Generate immutable offline COCO/SAHI pre-label `.txt` snapshots (FORBIDDEN on `test`)."""
    purpose = str(split_purpose or "").strip().lower()
    if purpose == "test":
        raise ValueError(
            "split_purpose='test' strictly forbids COCO/SAHI pre-labeling to prevent anchor bias"
        )
    if purpose not in {"train", "val", "audit"}:
        raise ValueError(f"Unsupported split_purpose {split_purpose!r}")

    src_dir = Path(frames_dir).resolve()
    snap_root = Path(snapshot_dir).resolve()
    snap_root.mkdir(parents=True, exist_ok=True)

    frames = sorted(
        p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    total_boxes = 0

    for img_path in frames:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        dets = list(invoke_detector(detector, img, conf_threshold=conf_threshold))
        if use_sahi:
            for x1, y1, x2, y2 in _tile_windows(w, h, sahi_tile_size, sahi_overlap):
                if x1 == 0 and y1 == 0 and x2 == w and y2 == h:
                    continue
                crop = img[y1:y2, x1:x2]
                for d in invoke_detector(detector, crop, conf_threshold=conf_threshold):
                    bx1, by1, bx2, by2 = d.bbox_xyxy
                    dets.append(
                        Detection(
                            (bx1 + x1, by1 + y1, bx2 + x1, by2 + y1),
                            d.confidence,
                            d.class_id,
                            d.class_name,
                        )
                    )
            dets = _nms_class_aware(dets)

        lines = [
            ln
            for ln in (_det_to_yolo_line(d, w, h) for d in dets)
            if ln is not None
        ]
        total_boxes += len(lines)
        (snap_root / f"{img_path.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )

    return {
        "frames_processed": len(frames),
        "boxes_generated": total_boxes,
        "used_sahi": bool(use_sahi),
        "snapshot_dir": snap_root.as_posix(),
    }


def _validate_zip_members_safe(
    zf: zipfile.ZipFile,
    *,
    max_uncompressed_bytes: int,
    max_entries: int = 10_000,
) -> list[zipfile.ZipInfo]:
    """Gate 1: Inspect every ZIP entry for member count, traversal (`..`), symlinks, bombs, or invalid extensions."""
    all_infos = zf.infolist()
    if max_entries > 0 and len(all_infos) > max_entries:
        raise ConfigValidationError(
            f"CVAT ZIP exceeds maximum archive member limit ({len(all_infos)} > {max_entries} entries)"
        )
    total_bytes = 0
    safe_infos: list[zipfile.ZipInfo] = []
    for info in all_infos:
        if info.is_dir():
            continue
        raw_name = info.filename.replace("\\", "/")
        if raw_name.startswith("/") or ":" in raw_name:
            raise ConfigValidationError(f"Zip-Slip unsafe absolute archive member: {info.filename!r}")
        parts = [p for p in raw_name.split("/") if p]
        if not parts or any(p in {"..", "."} for p in parts):
            raise ConfigValidationError(f"Zip-Slip path traversal detected: {info.filename!r}")
        unix_mode = (info.external_attr >> 16) & 0o170000
        if unix_mode == stat.S_IFLNK:
            raise ConfigValidationError(f"Zip-Slip symlink member forbidden: {info.filename!r}")
        ext = Path(raw_name).suffix.lower()
        if ext and ext not in _SAFE_ZIP_EXTS:
            raise ConfigValidationError(f"Unexpected file extension inside CVAT ZIP: {info.filename!r}")
        total_bytes += max(0, int(info.file_size))
        if total_bytes > max_uncompressed_bytes:
            raise ConfigValidationError(
                f"CVAT ZIP exceeds uncompressed byte limit ({max_uncompressed_bytes} bytes)"
            )
        safe_infos.append(info)
    return safe_infos


def _read_zip_member_text_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    remaining_bytes: int,
) -> tuple[str, int]:
    """Stream-decompress a ZIP member while enforcing the actual uncompressed byte budget (`[REQ-014-05]`)."""
    if remaining_bytes < 0:
        raise ConfigValidationError(
            f"CVAT ZIP exceeds uncompressed byte limit before reading {info.filename!r}"
        )
    chunks: list[bytes] = []
    read_total = 0
    try:
        with zf.open(info.filename, "r") as member_fp:
            while True:
                step = min(65536, max(1, remaining_bytes - read_total + 1))
                buf = member_fp.read(step)
                if not buf:
                    break
                read_total += len(buf)
                if read_total > remaining_bytes:
                    raise ConfigValidationError(
                        f"CVAT ZIP exceeds uncompressed byte limit while reading {info.filename!r}"
                    )
                chunks.append(buf)
        return b"".join(chunks).decode("utf-8"), read_total
    except zipfile.BadZipFile as exc:
        raise ConfigValidationError(
            f"Corrupted or spoofed ZIP member {info.filename!r} (CRC/size mismatch)"
        ) from exc
    except UnicodeDecodeError as exc:
        raise ConfigValidationError(
            f"Non-UTF8 text inside ZIP member {info.filename!r}"
        ) from exc


def _resolve_zip_class_remap(
    zf: zipfile.ZipFile,
    infos: Sequence[zipfile.ZipInfo],
    *,
    max_uncompressed_bytes: int,
) -> tuple[dict[int, int], int]:
    """Gate 2: Extract class mapping from bundled `data.yaml` / `obj.names`, defaulting to Campus6."""
    consumed = 0
    for info in infos:
        base = Path(info.filename.replace("\\", "/")).name.lower()
        if base == "data.yaml":
            txt, used = _read_zip_member_text_bounded(
                zf, info, remaining_bytes=max_uncompressed_bytes - consumed
            )
            consumed += used
            parsed = yaml.safe_load(txt) or {}
            if "names" in parsed and parsed["names"]:
                return build_class_id_remap(parsed["names"]), consumed
        elif base == "obj.names":
            txt, used = _read_zip_member_text_bounded(
                zf, info, remaining_bytes=max_uncompressed_bytes - consumed
            )
            consumed += used
            names = [
                ln.strip()
                for ln in txt.splitlines()
                if ln.strip()
            ]
            if names:
                return build_class_id_remap(names), consumed
    return {cid: cid for cid in EXPECTED_CAMPUS_CLASSES}, consumed


def import_cvat_yolo_zip(
    *,
    zip_path: Path,
    dest_labels_dir: Path,
    expected_stems: set[str] | Sequence[str],
    min_box_px_at_640: float = 4.0,
    max_uncompressed_bytes: int = 256 * 1024 * 1024,
    max_entries: int = 10_000,
) -> dict[str, Any]:
    """Validate and import a CVAT Ultralytics YOLO 1.0 ZIP through all 4 mandatory gates."""
    archive_path = Path(zip_path).resolve()
    dst_dir = Path(dest_labels_dir).resolve()
    allowed_stems = {str(s).strip() for s in expected_stems if str(s).strip()}
    if not allowed_stems:
        raise ValueError("expected_stems must be non-empty")

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = _validate_zip_members_safe(
            zf,
            max_uncompressed_bytes=max_uncompressed_bytes,
            max_entries=max_entries,
        )
        id_remap, consumed_bytes = _resolve_zip_class_remap(
            zf, infos, max_uncompressed_bytes=max_uncompressed_bytes
        )

        label_entries = [
            info
            for info in infos
            if info.filename.replace("\\", "/").lower().endswith(".txt")
            and Path(info.filename.replace("\\", "/")).name.lower()
            not in {"train.txt", "val.txt", "valid.txt", "test.txt", "obj.names"}
        ]

        # Gate 4 pre-flight: fail atomically before writing if ANY label stem falls outside task membership
        parsed_files: list[tuple[str, str]] = []
        for info in label_entries:
            stem = Path(info.filename.replace("\\", "/")).stem
            if stem not in allowed_stems:
                raise ValueError(
                    f"Task frame membership violation: unexpected label frame {stem!r}"
                )
            txt, used = _read_zip_member_text_bounded(
                zf, info, remaining_bytes=max_uncompressed_bytes - consumed_bytes
            )
            consumed_bytes += used
            parsed_files.append((stem, txt))

    dst_dir.mkdir(parents=True, exist_ok=True)
    accepted_boxes = 0
    empty_negative_frames = 0
    quarantined: list[dict[str, Any]] = []

    for stem, raw_text in parsed_files:
        clean_lines: list[str] = []
        for line_no, raw_ln in enumerate(raw_text.splitlines(), start=1):
            stripped = raw_ln.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 5:
                quarantined.append(
                    {"stem": stem, "line": line_no, "reason": "malformed_line", "raw": stripped}
                )
                continue
            try:
                src_cls = int(float(parts[0]))
                cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            except ValueError:
                quarantined.append(
                    {"stem": stem, "line": line_no, "reason": "non_numeric", "raw": stripped}
                )
                continue

            if src_cls not in id_remap:
                raise ValueError(
                    f"Class mapping error on {stem!r}:{line_no}: unknown class_id={src_cls}"
                )
            dst_cls = id_remap[src_cls]

            if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
                quarantined.append(
                    {"stem": stem, "line": line_no, "reason": "non_finite", "raw": stripped}
                )
                continue

            # Gate 3: Geometry bounds & tiny/collapsed box quarantine
            x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
            if (
                bw <= 0.0
                or bh <= 0.0
                or x1 < -_BOUND_EPS
                or y1 < -_BOUND_EPS
                or x2 > 1.0 + _BOUND_EPS
                or y2 > 1.0 + _BOUND_EPS
            ):
                quarantined.append(
                    {"stem": stem, "line": line_no, "reason": "out_of_bounds", "raw": stripped}
                )
                continue
            if bw * 640.0 < min_box_px_at_640 or bh * 640.0 < min_box_px_at_640:
                quarantined.append(
                    {
                        "stem": stem,
                        "line": line_no,
                        "reason": "tiny_or_collapsed",
                        "raw": stripped,
                    }
                )
                continue

            clean_lines.append(YoloBox(dst_cls, cx, cy, bw, bh).to_yolo_line())

        if not clean_lines:
            empty_negative_frames += 1
        accepted_boxes += len(clean_lines)
        (dst_dir / f"{stem}.txt").write_text(
            "\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8"
        )

    return {
        "accepted_frames": len(parsed_files),
        "accepted_boxes": accepted_boxes,
        "empty_negative_frames": empty_negative_frames,
        "quarantined": quarantined,
        "class_id_remap": id_remap,
    }


def _read_yolo_boxes(label_path: Path) -> list[YoloBox]:
    if not label_path.is_file():
        return []
    out: list[YoloBox] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        p = s.split()
        if len(p) >= 5:
            out.append(YoloBox(int(float(p[0])), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    return out


def _match_boxes_hungarian(
    boxes_a: Sequence[YoloBox],
    boxes_b: Sequence[YoloBox],
    *,
    iou_threshold: float,
    require_same_class: bool,
) -> list[tuple[int, int, float]]:
    if not boxes_a or not boxes_b:
        return []
    arr_a = np.asarray([b.to_xyxy_norm() for b in boxes_a], dtype=np.float64)
    arr_b = np.asarray([b.to_xyxy_norm() for b in boxes_b], dtype=np.float64)
    iou_mat = compute_iou_matrix(arr_a, arr_b)
    cost = np.full(iou_mat.shape, 1e6, dtype=np.float64)
    for i, ba in enumerate(boxes_a):
        for j, bb in enumerate(boxes_b):
            if require_same_class and ba.class_id != bb.class_id:
                continue
            if iou_mat[i, j] >= iou_threshold:
                cost[i, j] = -float(iou_mat[i, j])
    row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < 0.0:
            matches.append((int(r), int(c), float(iou_mat[r, c])))
    return matches


def compute_prelabel_qa_metrics(
    prelabel_dir: Path,
    human_dir: Path,
    *,
    iou_threshold: float = 0.50,
) -> dict[str, float | int]:
    """Compare immutable pre-label snapshot vs. human-corrected labels via Kuhn-Munkres."""
    pre_root = Path(prelabel_dir).resolve()
    hum_root = Path(human_dir).resolve()
    stems = sorted(
        {p.stem for p in pre_root.glob("*.txt")} | {p.stem for p in hum_root.glob("*.txt")}
    )

    tp = fp = fn = 0
    for stem in stems:
        pre_boxes = _read_yolo_boxes(pre_root / f"{stem}.txt")
        hum_boxes = _read_yolo_boxes(hum_root / f"{stem}.txt")
        matches = _match_boxes_hungarian(
            pre_boxes, hum_boxes, iou_threshold=iou_threshold, require_same_class=True
        )
        m = len(matches)
        tp += m
        fp += len(pre_boxes) - m
        fn += len(hum_boxes) - m

    pre_total = tp + fp
    hum_total = tp + fn
    union_total = tp + fp + fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_prelabel": (tp / pre_total) if pre_total > 0 else (1.0 if hum_total == 0 else 0.0),
        "recall_prelabel": (tp / hum_total) if hum_total > 0 else (1.0 if pre_total == 0 else 0.0),
        "fp_deleted_rate": (fp / pre_total) if pre_total > 0 else 0.0,
        "fn_added_rate": (fn / hum_total) if hum_total > 0 else 0.0,
        "edit_rate_union": ((fp + fn) / union_total) if union_total > 0 else 0.0,
    }


def compute_double_annotation_iaa(
    annotator_a_dir: Path,
    annotator_b_dir: Path,
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute localization+class `F1@0.50` and 7-class Cohen's kappa (`0..5 + background 6`)."""
    a_root = Path(annotator_a_dir).resolve()
    b_root = Path(annotator_b_dir).resolve()
    stems = sorted(
        {p.stem for p in a_root.glob("*.txt")} | {p.stem for p in b_root.glob("*.txt")}
    )

    cm = np.zeros((7, 7), dtype=np.int64)
    total_a = total_b = same_class_matches = 0

    for stem in stems:
        boxes_a = _read_yolo_boxes(a_root / f"{stem}.txt")
        boxes_b = _read_yolo_boxes(b_root / f"{stem}.txt")
        total_a += len(boxes_a)
        total_b += len(boxes_b)
        geom_matches = _match_boxes_hungarian(
            boxes_a, boxes_b, iou_threshold=iou_threshold, require_same_class=False
        )
        matched_a = {r for r, _, _ in geom_matches}
        matched_b = {c for _, c, _ in geom_matches}

        for r, c, _ in geom_matches:
            ca = boxes_a[r].class_id if boxes_a[r].class_id in EXPECTED_CAMPUS_CLASSES else 6
            cb = boxes_b[c].class_id if boxes_b[c].class_id in EXPECTED_CAMPUS_CLASSES else 6
            cm[ca, cb] += 1
            if ca == cb and ca < 6:
                same_class_matches += 1
        for i, ba in enumerate(boxes_a):
            if i not in matched_a:
                ca = ba.class_id if ba.class_id in EXPECTED_CAMPUS_CLASSES else 6
                cm[ca, 6] += 1
        for j, bb in enumerate(boxes_b):
            if j not in matched_b:
                cb = bb.class_id if bb.class_id in EXPECTED_CAMPUS_CLASSES else 6
                cm[6, cb] += 1

    f1_50 = (
        (2.0 * same_class_matches / (total_a + total_b))
        if (total_a + total_b) > 0
        else 1.0
    )

    n_total = int(cm.sum())
    if n_total == 0:
        kappa = 1.0
    else:
        po = float(np.trace(cm)) / n_total
        row_marg = cm.sum(axis=1).astype(np.float64)
        col_marg = cm.sum(axis=0).astype(np.float64)
        pe = float(np.dot(row_marg, col_marg)) / (n_total * n_total)
        kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)

    return {
        "iaa_f1_50": float(f1_50),
        "iaa_cohen_kappa": float(kappa),
        "same_class_matches": same_class_matches,
        "total_a": total_a,
        "total_b": total_b,
        "confusion_matrix_7x7": cm.tolist(),
    }


class CvatBridge:
    """Exports `Ultralytics YOLO Detection 1.0` & `MOT 1.1` ZIP bundles for CPU CVAT."""

    def __init__(self, *, repo_root: Path) -> None:
        self.repo_root = Path(repo_root).resolve()

    def export_yolo_bundle(
        self,
        *,
        frames_dir: Path,
        out_zip_path: Path,
        labels_dir: Path | None = None,
        class_names: Mapping[int, str] | None = None,
        split_name: str = "train",
    ) -> dict[str, Any]:
        """Write an Ultralytics YOLO Detection 1.0 ZIP bundle for local CVAT upload."""
        if split_name not in {"train", "val", "test"}:
            raise ValueError(f"split_name must be 'train', 'val', or 'test', got {split_name!r}")
        src_frames = Path(frames_dir).resolve()
        src_labels = Path(labels_dir).resolve() if labels_dir is not None else None
        zip_out = Path(out_zip_path).resolve()
        zip_out.parent.mkdir(parents=True, exist_ok=True)

        frames = sorted(
            p for p in src_frames.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        names_map = dict(class_names or EXPECTED_CAMPUS_CLASSES)
        split_lines: list[str] = []
        label_count = 0

        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for img_p in frames:
                arc_img = f"images/{split_name}/{img_p.name}"
                zf.write(img_p, arcname=arc_img)
                split_lines.append(f"./{arc_img}")
                if src_labels is not None:
                    lbl_p = src_labels / f"{img_p.stem}.txt"
                    if lbl_p.is_file():
                        zf.write(lbl_p, arcname=f"labels/{split_name}/{img_p.stem}.txt")
                        label_count += 1
            data_yaml = yaml.safe_dump(
                {
                    "path": ".",
                    split_name: f"{split_name}.txt",
                    "names": names_map,
                },
                sort_keys=False,
            )
            zf.writestr("data.yaml", data_yaml)
            zf.writestr(
                f"{split_name}.txt",
                "\n".join(split_lines) + ("\n" if split_lines else ""),
            )

        return {
            "zip_path": zip_out.as_posix(),
            "image_count": len(frames),
            "label_files": label_count,
            "split_name": split_name,
        }

    def export_mot11_bundle(
        self,
        *,
        frame_names: Sequence[str],
        out_zip_path: Path,
        frame_size: tuple[int, int] = (1920, 1080),
        fps: float = 25.0,
        gt_tracks: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Write a MOT 1.1 tracking ground-truth/export archive (`gt/gt.txt`, `labels.txt`, `seqinfo.ini`)."""
        zip_out = Path(out_zip_path).resolve()
        zip_out.parent.mkdir(parents=True, exist_ok=True)
        w, h = int(frame_size[0]), int(frame_size[1])

        gt_rows: list[str] = []
        for row in gt_tracks or ():
            fr = int(row["frame"])
            tid = int(row["track_id"])
            bx, by, bw, bh = row["bbox_xywh"]
            cls_idx = int(row.get("class_id", 0)) + 1
            gt_rows.append(
                f"{fr},{tid},{float(bx):.2f},{float(by):.2f},{float(bw):.2f},{float(bh):.2f},1,{cls_idx},1"
            )

        labels_txt = "\n".join(EXPECTED_CAMPUS_CLASSES[i] for i in sorted(EXPECTED_CAMPUS_CLASSES)) + "\n"
        seqinfo = (
            "[Sequence]\n"
            "name=campus_clip\n"
            "imDir=img1\n"
            f"frameRate={float(fps):.2f}\n"
            f"seqLength={len(frame_names)}\n"
            f"imWidth={w}\n"
            f"imHeight={h}\n"
            "imExt=.jpg\n"
        )
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("gt/labels.txt", labels_txt)
            zf.writestr("gt/gt.txt", "\n".join(gt_rows) + ("\n" if gt_rows else ""))
            zf.writestr("seqinfo.ini", seqinfo)

        return {
            "zip_path": zip_out.as_posix(),
            "frames": len(frame_names),
            "track_rows": len(gt_rows),
        }
