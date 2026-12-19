"""Domain file-explorer folder tree and strictly confined asset inspector (`[REQ-015-08]`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import secrets
from typing import Any
from urllib.parse import quote

import cv2

from video_analytics.common.config import ConfigValidationError, EXPECTED_CAMPUS_CLASSES
from video_analytics.common.logging import get_logger
from video_analytics.common.paths import ProjectPaths
from video_analytics.dataset.curation import MENUS_REFERENCE, THREE_CAUTIONS
from video_analytics.dataset.vault import probe_video_header

logger = get_logger("dataset.explorer")

_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".svg"})
_VIDEO_EXTS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
_WEIGHT_EXTS = frozenset({".pt", ".onnx", ".engine"})
_TEXT_EXTS = frozenset(
    {".yaml", ".yml", ".json", ".md", ".txt", ".csv", ".log", ".ini", ".cfg"}
)
VALID_EXPLORER_SORTS = frozenset({"name_asc", "name_desc", "size_desc", "type_asc"})


class ExplorerMediaDecodeError(ValueError):
    """Raised when an Explorer image or video cannot be decoded into a thumbnail."""


def normalize_explorer_sort(sort: str | None) -> str:
    """Normalize an Explorer directory/split sort mode (`name_asc` default)."""
    norm = str(sort or "").strip().lower()
    return norm if norm in VALID_EXPLORER_SORTS else "name_asc"


def allowed_explorer_roots(paths: ProjectPaths) -> tuple[Path, ...]:
    """Return canonical allowlisted directory roots accessible by Dataset Explorer."""
    roots = [
        *(d.resolve() for d in paths.raw_videos_dirs),
        paths.active_dataset_dir.resolve(),
        (paths.datasets_dir / ".snapshots").resolve(),
        paths.tracking_gt_dir.resolve(),
        paths.models_dir.resolve(),
    ]
    deduped: list[Path] = []
    for r in roots:
        if r not in deduped:
            deduped.append(r)
    return tuple(deduped)


def resolve_confined_explorer_path(
    repo_root: Path, paths: ProjectPaths, raw_path: str
) -> tuple[Path, str]:
    """Resolve `raw_path` strictly inside allowlisted Dataset Explorer roots (`[REQ-015-08]`)."""
    clean = str(raw_path or "").strip().replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    clean = clean.rstrip("/")
    parts = Path(clean).parts
    if (
        not clean
        or clean == "."
        or "\x00" in clean
        or clean.startswith("/")
        or ":" in clean
        or ".." in parts
        or any(p.lower().startswith(".env") for p in parts)
    ):
        raise ConfigValidationError("Invalid or disallowed Dataset Explorer path.")

    repo_res = repo_root.resolve()
    resolved = (repo_root / clean).resolve()

    runtime_res = paths.runtime_dir.resolve()
    if resolved == runtime_res or resolved.is_relative_to(runtime_res):
        raise ConfigValidationError(
            "Runtime state directory is excluded from Dataset Explorer."
        )

    data_readme = (paths.data_dir / "README.md").resolve()
    if resolved == data_readme and resolved.is_relative_to(repo_res):
        return resolved, resolved.relative_to(repo_res).as_posix()

    allowed = allowed_explorer_roots(paths)
    if not any(resolved == root or resolved.is_relative_to(root) for root in allowed):
        raise ConfigValidationError(
            "Path is outside allowlisted dataset, ground-truth, and model directories."
        )
    if not resolved.is_relative_to(repo_res):
        return resolved, clean
    return resolved, resolved.relative_to(repo_res).as_posix()


def describe_explorer_path(rel_path: str) -> str:
    """Return human-readable project documentation for any Dataset Explorer path."""
    low = rel_path.lower()
    name = Path(rel_path).name.lower()
    if name == "data.yaml":
        return "Ultralytics YOLO dataset manifest binding train/val/test split lists and the 6-class Campus6 taxonomy."
    if name == "annotations_meta.json":
        return "Per-frame provenance ledger recording source clip, timestamp, condition tag, human review state, and label source."
    if name.startswith("profile_report."):
        return "6-Point Dataset Health Profile summarizing class balance, box scale buckets, hard negatives, conditions, and leakage checks."
    if name == "freeze_manifest.json":
        return "Immutable freeze receipt storing SHA-256 dataset manifest digest, quality tier, thesis-readiness verdict, and snapshot pointer."
    if "/splits/" in f"/{low}" or low.endswith(("train.txt", "val.txt", "test.txt")):
        return "Leakage-free clip-grouped image path manifest consumed by YOLOv8 training and validation."
    if "/images" in f"/{low}":
        return "Extracted campus CCTV frame images sampled from raw video clips for 6-class detection training and evaluation."
    if "/labels" in f"/{low}":
        return "Normalized YOLO bounding-box annotations (`class_id xc yc w h`) paired 1:1 by stem with dataset images (empty `.txt` = verified hard negative)."
    if ".snapshots" in low:
        return "Point-in-time frozen dataset snapshot (`images/`, `labels/`, `splits/`, `data.yaml`, `freeze_manifest.json`) indexed by SHA-256 prefix."
    if "tracking_gt" in low:
        return "MOTChallenge multi-object tracking ground-truth sequences used to evaluate ByteTrack HOTA, MOTA, IDF1, and IDSW."
    if "models/weights" in low or low.endswith(".pt"):
        return "Cached pretrained COCO or fine-tuned Campus6 FP32 YOLOv8 detector weights."
    if "models/training" in low:
        return "Training run artifacts (`results.csv`, `args.yaml`, PR/confusion curves, and `weights/best.pt`)."
    if "video_records" in low or low.endswith((".mp4", ".avi", ".mov", ".mkv")):
        return "Raw recorded campus gate CCTV video clip used for frame extraction and Live Monitor playback."
    return "Project dataset or model artifact managed inside Dataset Studio."


def classify_explorer_file_kind(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _IMAGE_EXTS:
        return "image"
    if ext in _VIDEO_EXTS:
        return "video"
    if ext in _WEIGHT_EXTS:
        return "weight"
    if ext in _TEXT_EXTS:
        return "text"
    return "binary"


def _is_confined_explorer_target(
    resolved: Path,
    allowed: tuple[Path, ...],
    runtime_res: Path,
) -> bool:
    """Return True iff `resolved` lies inside an allowlisted root and outside `runtime_dir`."""
    if resolved == runtime_res or resolved.is_relative_to(runtime_res):
        return False
    return any(resolved == root or resolved.is_relative_to(root) for root in allowed)


def _dir_quick_stats(
    repo_root: Path,
    paths: ProjectPaths,
    folder: Path,
    *,
    max_depth: int = 2,
    folders_only: bool = True,
) -> tuple[int, int, list[dict[str, Any]]]:
    if not folder.is_dir():
        return 0, 0, []
    repo_res = repo_root.resolve()
    allowed = allowed_explorer_roots(paths)
    runtime_res = paths.runtime_dir.resolve()
    if not _is_confined_explorer_target(folder.resolve(), allowed, runtime_res):
        return 0, 0, []
    total_files = 0
    total_bytes = 0
    children: list[dict[str, Any]] = []
    try:
        entries = sorted(
            (
                e
                for e in folder.iterdir()
                if not e.name.startswith((".", "__pycache__")) or e.name == ".snapshots"
            ),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
    except OSError:
        return 0, 0, []

    for entry in entries:
        if entry.name.lower().startswith(".env"):
            continue
        try:
            res_entry = entry.resolve()
            if not _is_confined_explorer_target(res_entry, allowed, runtime_res):
                continue
            rel_entry = (
                res_entry.relative_to(repo_res).as_posix()
                if res_entry.is_relative_to(repo_res)
                else entry.as_posix()
            )
        except OSError:
            continue

        if entry.is_dir():
            sub_count = 0
            sub_bytes = 0
            sub_children: list[dict[str, Any]] = []
            if max_depth > 1:
                sub_count, sub_bytes, sub_children = _dir_quick_stats(
                    repo_root,
                    paths,
                    entry,
                    max_depth=max_depth - 1,
                    folders_only=folders_only,
                )
            else:
                try:
                    for f in entry.rglob("*"):
                        if f.name.startswith(".") or not f.is_file():
                            continue
                        if not _is_confined_explorer_target(f.resolve(), allowed, runtime_res):
                            continue
                        sub_count += 1
                        sub_bytes += f.stat().st_size
                except OSError:
                    pass
            total_files += sub_count
            total_bytes += sub_bytes
            children.append(
                {
                    "name": entry.name,
                    "path": rel_entry,
                    "kind": "directory",
                    "item_count": sub_count,
                    "total_bytes": sub_bytes,
                    "description": describe_explorer_path(rel_entry),
                    "children": sub_children[:200],
                }
            )
        elif entry.is_file():
            try:
                sz = entry.stat().st_size
            except OSError:
                sz = 0
            total_files += 1
            total_bytes += sz
            if (
                not folders_only
                and len(children) < 30
                and entry.suffix.lower() not in {".jpg", ".jpeg", ".png"}
            ):
                children.append(
                    {
                        "name": entry.name,
                        "path": rel_entry,
                        "kind": "file",
                        "preview_kind": classify_explorer_file_kind(entry),
                        "size_bytes": sz,
                        "description": describe_explorer_path(rel_entry),
                    }
                )
    return total_files, total_bytes, children


def collect_split_membership(paths: ProjectPaths) -> tuple[dict[str, list[str]], list[str]]:
    """Return `(by_split_filenames, unassigned_filenames)` across active dataset `images/`."""
    by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    assigned: set[str] = set()
    for sp in ("train", "val", "test"):
        sp_file = paths.split_path(sp)
        if not sp_file.is_file():
            continue
        seen: set[str] = set()
        for ln in sp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            clean = ln.strip().replace("\\", "/")
            if not clean:
                continue
            fname = Path(clean).name
            if fname not in seen:
                seen.add(fname)
                by_split[sp].append(fname)
                assigned.add(fname)

    img_dir = paths.dataset_images_dir
    disk_imgs = (
        sorted(
            p.name
            for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if img_dir.is_dir()
        else []
    )
    unassigned = [fn for fn in disk_imgs if fn not in assigned]
    return by_split, unassigned


def build_explorer_tree(
    repo_root: Path,
    paths: ProjectPaths,
    *,
    folders_only: bool = True,
) -> dict[str, Any]:
    """Build Dataset Studio file-explorer hierarchy across all 6 project roots (`[REQ-015-08]`)."""
    repo_res = repo_root.resolve()

    raw_children: list[dict[str, Any]] = []
    raw_total_files = 0
    raw_total_bytes = 0
    for r_dir, r_rel in zip(paths.raw_videos_dirs, paths.raw_videos_rel_dirs):
        fc, tb, ch = _dir_quick_stats(
            repo_root, paths, r_dir, max_depth=2, folders_only=folders_only
        )
        raw_total_files += fc
        raw_total_bytes += tb
        if r_dir.is_dir() or not raw_children:
            raw_children.append(
                {
                    "name": r_rel,
                    "path": r_rel,
                    "kind": "directory",
                    "exists": r_dir.is_dir(),
                    "item_count": fc,
                    "total_bytes": tb,
                    "description": "Configured raw campus CCTV video recording folder (`CVA_RAW_VIDEOS_DIR`).",
                    "children": ch,
                }
            )

    by_split, unassigned = collect_split_membership(paths)
    split_descriptions = {
        "train": "Training split frames consumed for YOLOv8 gradient updates (real CCTV + optional train-only synthetic augmentations).",
        "val": "Validation split frames (strictly real human-reviewed CCTV clips, zero clip overlap with train/test) used for checkpoint selection.",
        "test": "Held-out evaluation split frames (strictly real human-reviewed CCTV clips) reserved for final mAP@0.5 / mAP@0.5:0.95 reporting.",
        "unassigned": "Extracted draft frames in `images/` not yet included in `splits/*.txt` (unlabeled or awaiting `Build Splits`).",
    }
    split_children = [
        {
            "name": (
                f"{sp}/ ({len(by_split[sp])} frames)"
                if sp != "unassigned"
                else f"unassigned/ ({len(unassigned)} frames)"
            ),
            "label": f"{sp}/",
            "path": f"virtual://splits/{sp}",
            "virtual_split": sp,
            "kind": "virtual_split",
            "item_count": len(by_split[sp]) if sp != "unassigned" else len(unassigned),
            "description": split_descriptions[sp],
        }
        for sp in ("train", "val", "test", "unassigned")
    ]

    ds_fc, ds_tb, ds_children = _dir_quick_stats(
        repo_root, paths, paths.active_dataset_dir, max_depth=2, folders_only=folders_only
    )
    snap_dir = paths.datasets_dir / ".snapshots"
    snap_rel = (
        snap_dir.resolve().relative_to(repo_res).as_posix()
        if snap_dir.resolve().is_relative_to(repo_res)
        else f"{paths.datasets_rel}/.snapshots"
    )
    snap_fc, snap_tb, snap_children = _dir_quick_stats(
        repo_root, paths, snap_dir, max_depth=2, folders_only=folders_only
    )
    gt_fc, gt_tb, gt_children = _dir_quick_stats(
        repo_root, paths, paths.tracking_gt_dir, max_depth=2, folders_only=folders_only
    )
    mod_fc, mod_tb, mod_children = _dir_quick_stats(
        repo_root, paths, paths.models_dir, max_depth=3, folders_only=folders_only
    )

    roots: list[dict[str, Any]] = [
        {
            "key": "raw",
            "label": "Raw Video Recordings",
            "path": paths.primary_raw_videos_rel,
            "kind": "directory_group",
            "exists": any(d.is_dir() for d in paths.raw_videos_dirs),
            "item_count": raw_total_files,
            "total_bytes": raw_total_bytes,
            "description": "Source campus gate `.mp4` recordings sampled by Frames & Auto-Label and streamed in Live Monitor.",
            "children": raw_children,
        },
        {
            "key": "splits_view",
            "label": "Dataset Split Views (Train / Val / Test)",
            "path": "virtual://splits/train",
            "kind": "virtual_group",
            "exists": True,
            "item_count": sum(len(v) for v in by_split.values()) + len(unassigned),
            "total_bytes": 0,
            "description": "Logical view grouping active dataset frames by `splits/train.txt`, `val.txt`, `test.txt`, and unassigned drafts.",
            "children": split_children,
        },
        {
            "key": "dataset",
            "label": f"Active Dataset ({paths.active_dataset_dir.name})",
            "path": paths.active_dataset_rel,
            "kind": "directory",
            "exists": paths.active_dataset_dir.is_dir(),
            "item_count": ds_fc,
            "total_bytes": ds_tb,
            "description": "Physical active YOLO dataset tree (`images/`, `labels/`, `splits/`, `data.yaml`, `annotations_meta.json`, health & freeze reports).",
            "children": ds_children,
        },
        {
            "key": "snapshots",
            "label": "Frozen Snapshots (.snapshots)",
            "path": snap_rel,
            "kind": "directory",
            "exists": snap_dir.is_dir(),
            "item_count": snap_fc,
            "total_bytes": snap_tb,
            "description": "Immutable content-addressed dataset snapshots written when `snapshot_on_freeze` is enabled.",
            "children": snap_children,
        },
        {
            "key": "tracking_gt",
            "label": "Tracking Ground Truth (MOT)",
            "path": paths.tracking_gt_rel,
            "kind": "directory",
            "exists": paths.tracking_gt_dir.is_dir(),
            "item_count": gt_fc,
            "total_bytes": gt_tb,
            "description": "MOTChallenge sequence annotations (`data/tracking_gt/`) for HOTA / MOTA / IDF1 / IDSW evaluation.",
            "children": gt_children,
        },
        {
            "key": "models",
            "label": "Model Weights & Training Runs",
            "path": "models",
            "kind": "directory",
            "exists": paths.models_dir.is_dir(),
            "item_count": mod_fc,
            "total_bytes": mod_tb,
            "description": "Cached pretrained YOLOv8 weights (`models/weights/`) and fine-tuned run artifacts (`models/training/`).",
            "children": mod_children,
        },
    ]
    return {"active_dataset_path": paths.active_dataset_rel, "roots": roots}


def parse_yolo_label_file(lbl_path: Path) -> tuple[list[dict[str, Any]], str]:
    if not lbl_path.is_file():
        return [], ""
    raw_txt = lbl_path.read_text(encoding="utf-8", errors="replace")
    boxes: list[dict[str, Any]] = []
    for ln in raw_txt.splitlines():
        toks = ln.strip().split()
        if len(toks) < 5:
            continue
        try:
            cid = int(float(toks[0]))
            xc, yc, bw, bh = float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4])
        except ValueError:
            continue
        boxes.append(
            {
                "class_id": cid,
                "class_name": EXPECTED_CAMPUS_CLASSES.get(cid, f"class_{cid}"),
                "xc": round(xc, 6),
                "yc": round(yc, 6),
                "w": round(bw, 6),
                "h": round(bh, 6),
            }
        )
    return boxes, raw_txt


def _sort_explorer_items(
    items: list[dict[str, Any]], sort_mode: str
) -> list[dict[str, Any]]:
    """Sort Explorer items keeping directories first according to normalized `sort_mode`."""
    mode = normalize_explorer_sort(sort_mode)
    dirs = [it for it in items if it.get("kind") == "directory"]
    files = [it for it in items if it.get("kind") != "directory"]
    if mode == "name_desc":
        dirs.sort(
            key=lambda it: (str(it.get("name") or "").lower(), str(it.get("name") or "")),
            reverse=True,
        )
        files.sort(
            key=lambda it: (str(it.get("name") or "").lower(), str(it.get("name") or "")),
            reverse=True,
        )
    elif mode == "size_desc":
        dirs.sort(
            key=lambda it: (
                -int(it.get("size_bytes") or 0),
                str(it.get("name") or "").lower(),
                str(it.get("name") or ""),
            )
        )
        files.sort(
            key=lambda it: (
                -int(it.get("size_bytes") or 0),
                str(it.get("name") or "").lower(),
                str(it.get("name") or ""),
            )
        )
    elif mode == "type_asc":
        dirs.sort(
            key=lambda it: (
                str(it.get("preview_kind") or ""),
                str(it.get("name") or "").lower(),
                str(it.get("name") or ""),
            )
        )
        files.sort(
            key=lambda it: (
                str(it.get("preview_kind") or ""),
                str(it.get("name") or "").lower(),
                str(it.get("name") or ""),
            )
        )
    else:
        dirs.sort(
            key=lambda it: (str(it.get("name") or "").lower(), str(it.get("name") or ""))
        )
        files.sort(
            key=lambda it: (str(it.get("name") or "").lower(), str(it.get("name") or ""))
        )
    return dirs + files


def _build_explorer_ancestor_meta(
    repo_root: Path, paths: ProjectPaths, clean_rel: str
) -> tuple[str | None, list[dict[str, Any]]]:
    """Compute strictly confined `parent_path` and structured `breadcrumbs` for `clean_rel`."""
    parts = [p for p in PurePosixPath(clean_rel).parts if p and p not in {".", "/"}]
    breadcrumbs: list[dict[str, Any]] = []
    for idx in range(len(parts)):
        prefix = "/".join(parts[: idx + 1])
        is_confined = False
        conf_rel: str | None = None
        try:
            _res_p, conf_rel = resolve_confined_explorer_path(repo_root, paths, prefix)
            is_confined = True
        except ConfigValidationError:
            is_confined = False
        breadcrumbs.append(
            {
                "label": parts[idx],
                "path": conf_rel if is_confined else None,
                "clickable": is_confined,
            }
        )

    parent_path: str | None = None
    for idx in range(len(parts) - 2, -1, -1):
        prefix = "/".join(parts[: idx + 1])
        try:
            res_p, conf_rel = resolve_confined_explorer_path(repo_root, paths, prefix)
        except ConfigValidationError:
            continue
        if res_p.is_dir():
            parent_path = conf_rel
            break

    return parent_path, breadcrumbs


def _inspect_virtual_split(
    paths: ProjectPaths,
    split_name: str,
    *,
    page: int = 1,
    per_page: int = 60,
    q: str = "",
    sort: str = "name_asc",
) -> dict[str, Any]:
    norm = str(split_name or "").strip().lower()
    if norm not in {"train", "val", "test", "unassigned"}:
        raise ConfigValidationError(
            f"Invalid virtual split {split_name!r}; expected train, val, test, or unassigned."
        )
    sort_mode = normalize_explorer_sort(sort)
    by_split, unassigned = collect_split_membership(paths)
    fnames = unassigned if norm == "unassigned" else by_split[norm]
    q_low = str(q or "").strip().lower()
    if q_low:
        fnames = [fn for fn in fnames if q_low in fn.lower()]

    meta_frames: dict[str, dict[str, Any]] = {}
    meta_path = paths.active_dataset_dir / "annotations_meta.json"
    if meta_path.is_file():
        try:
            raw_m = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw_m, dict) and isinstance(raw_m.get("frames"), dict):
                meta_frames = raw_m["frames"]
        except Exception:
            pass

    class_counts = {cname: 0 for cname in EXPECTED_CAMPUS_CLASSES.values()}
    empty_count = 0
    unlabeled_count = 0
    all_rows: list[dict[str, Any]] = []
    for fn in fnames:
        img_abs = paths.dataset_images_dir / fn
        rel_img = f"{paths.dataset_images_rel}/{fn}"
        lbl_abs = paths.dataset_labels_dir / f"{Path(fn).stem}.txt"
        has_lbl = lbl_abs.is_file()
        boxes, _txt = parse_yolo_label_file(lbl_abs) if has_lbl else ([], "")
        if not has_lbl:
            unlabeled_count += 1
        elif not boxes:
            empty_count += 1
        for bx in boxes:
            cname = bx["class_name"]
            if cname in class_counts:
                class_counts[cname] += 1
        fmeta = meta_frames.get(fn) or {}
        sz = img_abs.stat().st_size if img_abs.is_file() else 0
        enc_img = quote(rel_img, safe="/")
        all_rows.append(
            {
                "name": fn,
                "path": rel_img,
                "kind": "file",
                "preview_kind": "image",
                "size_bytes": sz,
                "split": norm,
                "has_label_file": has_lbl,
                "box_count": len(boxes),
                "condition": fmeta.get("condition") or "day",
                "label_source": fmeta.get("label_source") or ("human" if has_lbl else "unlabeled"),
                "reviewed": bool(fmeta.get("reviewed", False)),
                "media_url": f"/api/dataset/explorer/media?path={enc_img}",
                "thumb_url": f"/api/dataset/explorer/thumb?path={enc_img}",
            }
        )

    all_rows = _sort_explorer_items(all_rows, sort_mode)
    eff_per = max(1, min(200, int(per_page)))
    total = len(all_rows)
    total_pages = max(1, (total + eff_per - 1) // eff_per)
    eff_page = min(max(1, int(page)), total_pages)
    start = (eff_page - 1) * eff_per
    desc_map = {
        "train": "Leakage-free training frames listed in `splits/train.txt`.",
        "val": "Validation frames listed in `splits/val.txt` (human-reviewed real CCTV clips).",
        "test": "Held-out test frames listed in `splits/test.txt` (human-reviewed real CCTV clips).",
        "unassigned": "Extracted draft images in `images/` not currently assigned to `train`, `val`, or `test`.",
    }
    return {
        "kind": "virtual_split",
        "preview_kind": "directory",
        "split": norm,
        "name": f"{norm}/",
        "path": f"virtual://splits/{norm}",
        "parent_path": None,
        "breadcrumbs": [
            {"label": "virtual://splits", "path": None, "clickable": False},
            {"label": f"{norm}/", "path": f"virtual://splits/{norm}", "clickable": True},
        ],
        "description": desc_map[norm],
        "sort": sort_mode,
        "total": total,
        "total_items": total,
        "total_pages": total_pages,
        "page": eff_page,
        "per_page": eff_per,
        "empty_frame_count": empty_count,
        "unlabeled_frame_count": unlabeled_count,
        "class_counts": class_counts,
        "items": all_rows[start : start + eff_per],
    }


def inspect_explorer_node(
    repo_root: Path,
    paths: ProjectPaths,
    node_path: str = "",
    *,
    virtual_split: str = "",
    page: int = 1,
    per_page: int = 60,
    q: str = "",
    sort: str = "name_asc",
    detector_models: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect a confined directory, virtual split, image+boxes, video, weight, or text manifest (`[REQ-015-08]`)."""
    raw_p = str(node_path or "").strip()
    v_sp = str(virtual_split or "").strip()
    sort_mode = normalize_explorer_sort(sort)
    if v_sp:
        return _inspect_virtual_split(
            paths, v_sp, page=page, per_page=per_page, q=q, sort=sort_mode
        )
    if raw_p.startswith("virtual://splits/"):
        sp_part = raw_p.split("virtual://splits/", 1)[1].strip("/")
        return _inspect_virtual_split(
            paths, sp_part, page=page, per_page=per_page, q=q, sort=sort_mode
        )

    target, clean_rel = resolve_confined_explorer_path(repo_root, paths, raw_p)
    repo_res = repo_root.resolve()
    if not target.exists():
        raise FileNotFoundError(f"Explorer path does not exist: {clean_rel}")
    parent_path, breadcrumbs = _build_explorer_ancestor_meta(repo_root, paths, clean_rel)

    if target.is_dir():
        allowed = allowed_explorer_roots(paths)
        runtime_res = paths.runtime_dir.resolve()
        q_low = str(q or "").strip().lower()
        entries = sorted(
            (
                e
                for e in target.iterdir()
                if not e.name.startswith((".", "__pycache__")) or e.name == ".snapshots"
            ),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
        rows: list[dict[str, Any]] = []
        dir_bytes = 0
        for e in entries:
            if e.name.lower().startswith(".env") or (q_low and q_low not in e.name.lower()):
                continue
            try:
                e_res = e.resolve()
                if not _is_confined_explorer_target(e_res, allowed, runtime_res):
                    continue
                e_rel = (
                    e_res.relative_to(repo_res).as_posix()
                    if e_res.is_relative_to(repo_res)
                    else f"{clean_rel}/{e.name}"
                )
            except OSError:
                continue
            if e.is_dir():
                cnt = sum(1 for x in e.iterdir() if not x.name.startswith("."))
                rows.append(
                    {
                        "name": e.name,
                        "path": e_rel,
                        "kind": "directory",
                        "preview_kind": "directory",
                        "item_count": cnt,
                        "size_bytes": 0,
                        "description": describe_explorer_path(e_rel),
                    }
                )
            elif e.is_file():
                sz = e.stat().st_size
                dir_bytes += sz
                pk = classify_explorer_file_kind(e)
                enc_rel = quote(e_rel, safe="/")
                has_thumb = pk in {"image", "video"}
                rows.append(
                    {
                        "name": e.name,
                        "path": e_rel,
                        "kind": "file",
                        "preview_kind": pk,
                        "size_bytes": sz,
                        "media_url": (
                            f"/api/dataset/explorer/media?path={enc_rel}"
                            if has_thumb
                            else None
                        ),
                        "thumb_url": (
                            f"/api/dataset/explorer/thumb?path={enc_rel}"
                            if has_thumb
                            else None
                        ),
                        "description": describe_explorer_path(e_rel),
                    }
                )
        rows = _sort_explorer_items(rows, sort_mode)
        eff_per = max(1, min(200, int(per_page)))
        total = len(rows)
        total_pages = max(1, (total + eff_per - 1) // eff_per)
        eff_page = min(max(1, int(page)), total_pages)
        start = (eff_page - 1) * eff_per
        paged_items = rows[start : start + eff_per]

        # Hydrate box_count / has_label_file only for the paginated slice of active images/
        if target.resolve() == paths.dataset_images_dir.resolve():
            for it in paged_items:
                if it.get("kind") == "file" and it.get("preview_kind") == "image":
                    lbl_abs = paths.dataset_labels_dir / f"{Path(str(it['name'])).stem}.txt"
                    has_lbl = lbl_abs.is_file()
                    boxes, _txt = parse_yolo_label_file(lbl_abs) if has_lbl else ([], "")
                    it["has_label_file"] = has_lbl
                    it["box_count"] = len(boxes)

        return {
            "kind": "directory",
            "preview_kind": "directory",
            "name": target.name,
            "path": clean_rel,
            "parent_path": parent_path,
            "breadcrumbs": breadcrumbs,
            "description": describe_explorer_path(clean_rel),
            "sort": sort_mode,
            "total": total,
            "total_items": total,
            "total_pages": total_pages,
            "total_bytes": dir_bytes,
            "page": eff_page,
            "per_page": eff_per,
            "items": paged_items,
        }

    sz = target.stat().st_size
    pkind = classify_explorer_file_kind(target)
    base_info: dict[str, Any] = {
        "kind": "file",
        "preview_kind": pkind,
        "name": target.name,
        "path": clean_rel,
        "parent_path": parent_path,
        "breadcrumbs": breadcrumbs,
        "size_bytes": sz,
        "description": describe_explorer_path(clean_rel),
    }

    if pkind == "image":
        img_arr = cv2.imread(str(target))
        h, w = img_arr.shape[:2] if img_arr is not None else (0, 0)
        cand_lbl = target.parent.parent / "labels" / f"{target.stem}.txt"
        if not cand_lbl.is_file():
            cand_lbl = paths.dataset_labels_dir / f"{target.stem}.txt"
        has_lbl = cand_lbl.is_file()
        boxes, lbl_txt = parse_yolo_label_file(cand_lbl) if has_lbl else ([], "")
        lbl_rel = (
            cand_lbl.resolve().relative_to(repo_res).as_posix()
            if has_lbl and cand_lbl.resolve().is_relative_to(repo_res)
            else None
        )
        by_split, _un = collect_split_membership(paths)
        img_split = next(
            (sp_n for sp_n, sp_list in by_split.items() if target.name in sp_list),
            "unassigned",
        )
        provenance: dict[str, Any] = {}
        meta_file = target.parent.parent / "annotations_meta.json"
        if not meta_file.is_file():
            meta_file = paths.active_dataset_dir / "annotations_meta.json"
        if meta_file.is_file():
            try:
                raw_m = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(raw_m, dict) and isinstance(raw_m.get("frames"), dict):
                    provenance = dict(raw_m["frames"].get(target.name) or {})
            except Exception:
                provenance = {}
        base_info.update(
            {
                "width": w,
                "height": h,
                "split": img_split,
                "has_label_file": has_lbl,
                "label_path": lbl_rel,
                "label_text": lbl_txt,
                "box_count": len(boxes),
                "boxes": boxes,
                "provenance": provenance,
                "media_url": f"/api/dataset/explorer/media?path={quote(clean_rel, safe='/')}",
                "thumb_url": f"/api/dataset/explorer/thumb?path={quote(clean_rel, safe='/')}",
            }
        )
        return base_info

    if pkind == "video":
        base_info.update(
            {
                "video_meta": probe_video_header(target),
                "media_url": f"/api/dataset/explorer/media?path={quote(clean_rel, safe='/')}",
                "thumb_url": f"/api/dataset/explorer/thumb?path={quote(clean_rel, safe='/')}",
            }
        )
        return base_info

    if pkind == "weight":
        with target.open("rb") as fh:
            head_sha = hashlib.sha256(fh.read(65536)).hexdigest()[:16]
        registered = [
            dm
            for dm in (detector_models or [])
            if str(dm.get("weights_path") or "").replace("\\", "/") == clean_rel
        ]
        base_info["weight_meta"] = {
            "size_mb": round(sz / (1024 * 1024), 2),
            "header_sha256_16": head_sha,
            "registered_models": registered,
        }
        return base_info

    if pkind == "text":
        max_bytes = 65536
        with target.open("rb") as fh:
            chunk = fh.read(max_bytes)
        txt = chunk.decode("utf-8", errors="replace")
        base_info.update(
            {
                "text_content": txt,
                "text_preview": txt,
                "truncated": sz > max_bytes,
                "line_count": txt.count("\n") + (1 if txt and not txt.endswith("\n") else 0),
            }
        )
        return base_info

    return base_info


def resolve_explorer_media_path(
    repo_root: Path, paths: ProjectPaths, raw_path: str
) -> Path:
    """Resolve a strictly confined image or video file for preview rendering (`[REQ-015-08]`)."""
    target, clean_rel = resolve_confined_explorer_path(repo_root, paths, raw_path)
    if not target.is_file():
        raise FileNotFoundError(f"Media file not found: {clean_rel}")
    ext = target.suffix.lower()
    if ext not in (_IMAGE_EXTS | _VIDEO_EXTS):
        raise ConfigValidationError(f"Unsupported preview media extension: {ext!r}")
    return target


def create_explorer_thumbnail(
    repo_root: Path,
    paths: ProjectPaths,
    raw_path: str,
    *,
    max_width: int = 320,
) -> Path:
    """Generate and atomically cache a resized JPEG thumbnail (or direct `.svg` path) for any confined Explorer media."""
    src = resolve_explorer_media_path(repo_root, paths, raw_path)
    _target, clean_rel = resolve_confined_explorer_path(repo_root, paths, raw_path)
    ext = src.suffix.lower()
    if ext == ".svg":
        return src

    safe_w = max(64, min(640, int(max_width)))
    st = src.stat()
    key = hashlib.sha1(
        f"{clean_rel}|{st.st_mtime_ns}|{st.st_size}|{safe_w}".encode("utf-8")
    ).hexdigest()
    thumb_dir = paths.interim_dir / "explorer_thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    out_path = thumb_dir / f"{key}.jpg"
    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path

    frame = None
    if ext in _VIDEO_EXTS:
        cap = cv2.VideoCapture(str(src))
        try:
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                target_idx = (
                    min(15, max(0, total_frames // 4)) if total_frames > 1 else 0
                )
                if target_idx > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_idx))
                ok, img = cap.read()
                if not ok or img is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                    ok, img = cap.read()
                if ok and img is not None:
                    frame = img
        finally:
            cap.release()
    else:
        frame = cv2.imread(str(src), cv2.IMREAD_COLOR)

    if frame is None or getattr(frame, "size", 0) == 0:
        raise ExplorerMediaDecodeError(f"Unable to decode media preview: {clean_rel}")

    h, w = frame.shape[:2]
    if w > safe_w:
        new_h = max(1, int(round(h * (safe_w / float(w)))))
        frame = cv2.resize(frame, (safe_w, new_h), interpolation=cv2.INTER_AREA)

    ok_enc, encoded = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
    )
    if not ok_enc:
        raise ExplorerMediaDecodeError(
            f"Failed to encode JPEG thumbnail for {clean_rel}"
        )

    tmp_path = thumb_dir / f"._tmp_{key}_{secrets.token_hex(4)}.jpg"
    try:
        tmp_path.write_bytes(encoded.tobytes())
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def build_dataset_studio_context(paths: ProjectPaths) -> dict[str, Any]:
    """Load cached 6-Point Dataset Health Profile + 8-Menu & Three Cautions metadata."""
    ds_dir = paths.active_dataset_dir
    report_path = ds_dir / "profile_report.json"
    has_cached_report = False
    profile: dict[str, Any] | None = None

    if report_path.is_file():
        try:
            profile = json.loads(report_path.read_text(encoding="utf-8"))
            has_cached_report = True
        except Exception as exc:
            logger.warning("Failed to parse cached profile_report.json: %s", exc)

    if profile is None:
        splits_counts = {
            sp: (
                sum(
                    1
                    for ln in paths.split_path(sp).read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                )
                if paths.split_path(sp).is_file()
                else 0
            )
            for sp in ("train", "val", "test")
        }
        zero_classes = {cname: 0 for cname in EXPECTED_CAMPUS_CLASSES.values()}
        profile = {
            "generated_at_utc": None,
            "total_images": sum(splits_counts.values()),
            "total_boxes": 0,
            "splits": splits_counts,
            "class_distribution": {
                "counts": dict(zero_classes),
                "shares_pct": {cname: 0.0 for cname in EXPECTED_CAMPUS_CLASSES.values()},
                "by_split": {sp: dict(zero_classes) for sp in ("train", "val", "test")},
                "max_count": 0,
                "min_count": 0,
                "imbalance_ratio": 0.0,
                "rare_classes": ["bicycle", "motorcycle"],
            },
            "empty_label_images": {
                "total": 0,
                "pct": 0.0,
                "by_split": {"train": 0, "val": 0, "test": 0},
            },
            "box_size_distribution": {
                "small": 0,
                "medium": 0,
                "large": 0,
                "by_class": {
                    c: {"small": 0, "medium": 0, "large": 0}
                    for c in EXPECTED_CAMPUS_CLASSES.values()
                },
            },
            "per_session_counts": [],
            "near_duplicates": {
                "max_hamming": 4,
                "session_split_overlaps": [],
                "cross_split_pairs": [],
            },
            "annotation_issues": {"total": 0, "counts_by_type": {}, "items": []},
        }

    version_registry: list[dict[str, str]] = []
    readme_path = paths.data_dir / "README.md"
    if readme_path.is_file():
        in_reg = False
        for ln in readme_path.read_text(encoding="utf-8").splitlines():
            stripped = ln.strip()
            if stripped.startswith("## Frozen Dataset Version Registry"):
                in_reg = True
                continue
            if in_reg:
                if stripped.startswith("## "):
                    break
                if (
                    stripped.startswith("|")
                    and "Project Name" not in stripped
                    and ":---" not in stripped
                ):
                    cells = [c.strip().strip("`") for c in stripped.strip("|").split("|")]
                    if len(cells) >= 6:
                        version_registry.append(
                            {
                                "project_name": cells[0],
                                "version": cells[1],
                                "preprocess": cells[2],
                                "images": cells[3],
                                "boxes": cells[4],
                                "exported_utc": cells[5],
                            }
                        )

    weather_summary = {
        "train_real": 0,
        "train_syn_night": 0,
        "train_syn_fog": 0,
        "train_syn_rain": 0,
        "train_syn_total": 0,
        "val_total": 0,
        "test_total": 0,
        "val_test_synthetic": 0,
    }
    for sp_name in ("train", "val", "test"):
        sp_file = paths.split_path(sp_name)
        if not sp_file.is_file():
            continue
        for raw_ln in sp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip().lower()
            if not ln:
                continue
            is_syn = any(tok in ln for tok in ("_syn_night", "_syn_fog", "_syn_rain"))
            if sp_name == "train":
                for key, tok in (
                    ("train_syn_night", "_syn_night"),
                    ("train_syn_fog", "_syn_fog"),
                    ("train_syn_rain", "_syn_rain"),
                ):
                    if tok in ln:
                        weather_summary[key] += 1
                        weather_summary["train_syn_total"] += 1
                        break
                else:
                    weather_summary["train_real"] += 1
            else:
                weather_summary[f"{sp_name}_total"] += 1
                if is_syn:
                    weather_summary["val_test_synthetic"] += 1

    freeze_info: dict[str, Any] | None = None
    frz_path = ds_dir / "freeze_manifest.json"
    if frz_path.is_file():
        try:
            raw_frz = json.loads(frz_path.read_text(encoding="utf-8"))
            freeze_info = {
                "manifest_sha256": raw_frz.get("manifest_sha256"),
                "manifest_hash_version": raw_frz.get("manifest_hash_version", 1),
                "quality_tier": raw_frz.get("quality_tier"),
                "thesis_eval_ready": raw_frz.get("thesis_eval_ready"),
                "provenance": raw_frz.get("provenance"),
                "snapshot_dir": raw_frz.get("snapshot_dir"),
            }
        except (OSError, ValueError, TypeError):
            freeze_info = None

    return {
        "dataset_path": paths.active_dataset_rel,
        "has_cached_report": has_cached_report,
        "splits": profile.get("splits", {"train": 0, "val": 0, "test": 0}),
        "profile": profile,
        "weather_summary": weather_summary,
        "freeze_info": freeze_info,
        "menus_reference": list(MENUS_REFERENCE),
        "three_cautions": list(THREE_CAUTIONS),
        "version_registry": version_registry,
    }
