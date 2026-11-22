"""Unified Project Data & Model Vault Indexer and Validated Video Upload Service (`[REQ-CVA-22..23]`).

Exposes on-disk project datasets and model weights cleanly to the web UI without duplicating files:
  * `raw_videos`: `data/raw/video_records/**` (read-only thesis clips) + `data/raw/uploads/**`
  * `train_data`: `data/datasets/campus6/splits/train.txt` + `data/raw/legacy_classification_crops/train/images`
  * `val_data`:   `data/datasets/campus6/splits/val.txt` + `data/raw/legacy_classification_crops/val/images`
  * `test_data`:  `data/datasets/campus6/splits/test.txt` + `data/tracking_gt` + `data/raw/legacy_classification_crops/test/images`
  * `pretrained_models`: `yolov8{n,s,m}.pt` (`models/weights/`) + `data/raw/web_supplement/*`
  * `trained_models`: Fine-tuned `.pt` weights (`models/weights/`, `models/training/`) + DB `ModelVersion` metadata
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, BinaryIO

import cv2

from video_analytics.capture.video_source import VALID_VIDEO_FILE_EXTS
from video_analytics.common.config import ConfigValidationError, VALID_YOLO_SCALES

VALID_VAULT_CATEGORIES: tuple[str, ...] = (
    "raw_videos",
    "train_data",
    "val_data",
    "test_data",
    "pretrained_models",
    "trained_models",
)
VALID_UPLOAD_VIDEO_EXTS: tuple[str, ...] = VALID_VIDEO_FILE_EXTS

ALLOWED_MEDIA_PREFIXES: tuple[str, ...] = (
    "data/raw/",
    "data/datasets/",
    "data/interim/",
    "data/tracking_gt/",
)
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_VIDEO_EXTS = set(VALID_VIDEO_FILE_EXTS)
_ALLOWED_MEDIA_EXTS = _IMAGE_EXTS | _VIDEO_EXTS
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _iter_files_fast(root: Path, allowed_exts: set[str] | None = None) -> list[Path]:
    """Iterative `os.scandir` traversal avoiding slow `Path.rglob` stat storms on NTFS."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    stack = [root]
    while stack:
        curr = stack.pop()
        try:
            with os.scandir(curr) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or name.startswith("._tmp_"):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        if allowed_exts is not None:
                            ext = os.path.splitext(name)[1].lower()
                            if ext not in allowed_exts:
                                continue
                        found.append(Path(entry.path))
        except OSError:
            continue
    found.sort()
    return found


def _count_nonempty_lines(lbl_path: Path) -> int:
    if not lbl_path.is_file():
        return 0
    try:
        return sum(
            1
            for ln in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip()
        )
    except OSError:
        return 0


class DataVaultService:
    """Fast paginated indexer, media path guard, and atomic video uploader for `/vault`."""

    def __init__(self, *, repo_root: Path, cache_ttl_s: float = 3.0) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.cache_ttl_s = float(cache_ttl_s)
        self._lock = threading.Lock()
        self._cached_at: float = 0.0
        self._cached_index: dict[str, list[dict[str, Any]]] | None = None

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cached_index = None
            self._cached_at = 0.0

    def _rel_posix(self, p: Path) -> str:
        return p.resolve().relative_to(self.repo_root).as_posix()

    def resolve_media_file(self, rel_path: str) -> Path:
        """Validate `rel_path` strictly inside allowlisted `data/` media folders."""
        clean = str(rel_path or "").strip().replace("\\", "/")
        if not clean or clean.startswith("/") or ".." in clean.split("/"):
            raise ConfigValidationError(f"Unsafe media path: {rel_path!r}")
        if not any(clean.startswith(pref) for pref in ALLOWED_MEDIA_PREFIXES):
            raise ConfigValidationError(
                f"Media path {clean!r} is outside allowed data directories."
            )

        resolved = (self.repo_root / clean).resolve()
        try:
            norm_rel = resolved.relative_to(self.repo_root).as_posix()
        except ValueError as exc:
            raise ConfigValidationError("Media path escapes repository root.") from exc

        if not any(norm_rel.startswith(pref) for pref in ALLOWED_MEDIA_PREFIXES):
            raise ConfigValidationError("Media path escapes allowed data prefix.")
        if resolved.name.startswith(".") or resolved.suffix.lower() not in _ALLOWED_MEDIA_EXTS:
            raise ConfigValidationError(
                f"Unsupported media file type: {resolved.suffix!r}"
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"Media file not found: {norm_rel}")
        return resolved

    def _load_campus6_meta(self) -> dict[str, Any]:
        meta_file = self.repo_root / "data" / "datasets" / "campus6" / "annotations_meta.json"
        if meta_file.is_file():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("frames"), dict):
                    return data["frames"]
            except Exception:
                pass
        return {}

    def _read_split_entries(self, split_name: str) -> list[Path]:
        sp_file = (
            self.repo_root / "data" / "datasets" / "campus6" / "splits" / f"{split_name}.txt"
        )
        if not sp_file.is_file():
            return []
        paths: list[Path] = []
        for raw_ln in sp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            p = (self.repo_root / ln).resolve()
            try:
                p.relative_to(self.repo_root)
            except ValueError:
                continue
            if p.is_file():
                paths.append(p)
        return paths

    def _build_index(
        self, db_models: list[dict[str, Any]] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Build lightweight file entry descriptors across all 6 categories."""
        # 1. Raw Videos (`uploads` newest first + `video_records`)
        uploads_dir = self.repo_root / "data" / "raw" / "uploads"
        records_dir = self.repo_root / "data" / "raw" / "video_records"
        upload_vids = sorted(
            _iter_files_fast(uploads_dir, _VIDEO_EXTS),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        record_vids = _iter_files_fast(records_dir, _VIDEO_EXTS)

        raw_items: list[dict[str, Any]] = []
        for grp, paths in (("upload", upload_vids), ("cctv_record", record_vids)):
            for p in paths:
                st = p.stat()
                rel = self._rel_posix(p)
                raw_items.append(
                    {
                        "kind": "video",
                        "name": p.name,
                        "repo_path": rel,
                        "folder": p.parent.relative_to(self.repo_root).as_posix(),
                        "source_group": grp,
                        "size_bytes": int(st.st_size),
                        "modified_utc": datetime.fromtimestamp(
                            st.st_mtime, tz=timezone.utc
                        ).isoformat(),
                    }
                )

        # 2–4. Train / Val / Test Data (`campus6` splits + `legacy_classification_crops` + `tracking_gt`)
        split_buckets: dict[str, list[dict[str, Any]]] = {
            "train_data": [],
            "val_data": [],
            "test_data": [],
        }
        for sp_short, bucket_key in (
            ("train", "train_data"),
            ("val", "val_data"),
            ("test", "test_data"),
        ):
            for p in self._read_split_entries(sp_short):
                rel = self._rel_posix(p)
                lbl = (
                    self.repo_root
                    / "data"
                    / "datasets"
                    / "campus6"
                    / "labels"
                    / f"{p.stem}.txt"
                )
                split_buckets[bucket_key].append(
                    {
                        "kind": "image",
                        "name": p.name,
                        "repo_path": rel,
                        "dataset_tier": "campus6",
                        "split": sp_short,
                        "_label_path": lbl,
                    }
                )
            leg_dir = (
                self.repo_root
                / "data"
                / "raw"
                / "legacy_classification_crops"
                / sp_short
                / "images"
            )
            leg_lbl_dir = leg_dir.parent / "labels"
            for p in _iter_files_fast(leg_dir, _IMAGE_EXTS):
                rel = self._rel_posix(p)
                split_buckets[bucket_key].append(
                    {
                        "kind": "image",
                        "name": p.name,
                        "repo_path": rel,
                        "dataset_tier": "legacy_crop",
                        "split": sp_short,
                        "_label_path": leg_lbl_dir / f"{p.stem}.txt",
                    }
                )

        trk_gt_dir = self.repo_root / "data" / "tracking_gt"
        for p in _iter_files_fast(trk_gt_dir, None):
            rel = self._rel_posix(p)
            split_buckets["test_data"].append(
                {
                    "kind": "gt_manifest",
                    "name": p.name,
                    "repo_path": rel,
                    "dataset_tier": "tracking_gt",
                    "split": "test",
                    "size_bytes": int(p.stat().st_size),
                }
            )

        # 5. Pretrained Models (`yolov8n/s/m.pt` + `web_supplement`)
        pretrained_items: list[dict[str, Any]] = []
        weights_dir = self.repo_root / "models" / "weights"
        for sc in sorted(VALID_YOLO_SCALES):
            w_file = weights_dir / f"{sc}.pt"
            is_cached = w_file.is_file()
            pretrained_items.append(
                {
                    "kind": "pretrained_weight",
                    "name": f"{sc}.pt",
                    "scale": sc,
                    "repo_path": f"models/weights/{sc}.pt",
                    "cached_locally": is_cached,
                    "size_bytes": int(w_file.stat().st_size) if is_cached else 0,
                    "precision": "FP32",
                }
            )
        web_sup_dir = self.repo_root / "data" / "raw" / "web_supplement"
        for p in _iter_files_fast(web_sup_dir, _IMAGE_EXTS):
            pretrained_items.append(
                {
                    "kind": "image",
                    "name": p.name,
                    "repo_path": self._rel_posix(p),
                    "dataset_tier": "web_supplement",
                    "split": "train",
                }
            )

        # 6. Trained Checkpoints & Runs (`models/weights/*`, `models/training/*`, DB `ModelVersion`)
        trained_items: list[dict[str, Any]] = []
        seen_weights: set[str] = {f"models/weights/{sc}.pt" for sc in VALID_YOLO_SCALES}
        if db_models:
            for dm in db_models:
                wp = str(dm.get("weights_path") or "")
                w_abs = (self.repo_root / wp).resolve() if wp else None
                exists_on_disk = bool(w_abs and w_abs.is_file())
                if wp:
                    seen_weights.add(wp)
                trained_items.append(
                    {
                        "kind": "trained_model",
                        "model_id": dm.get("model_id"),
                        "name": f"{dm.get('name')} ({dm.get('version')})",
                        "repo_path": wp or "models/weights/",
                        "cached_locally": exists_on_disk,
                        "size_bytes": int(w_abs.stat().st_size) if exists_on_disk and w_abs else 0,
                        "gate_certified": bool(dm.get("gate_certified", False)),
                        "precision": "FP32",
                    }
                )

        for p in _iter_files_fast(weights_dir, {".pt"}):
            rel = self._rel_posix(p)
            if rel in seen_weights:
                continue
            seen_weights.add(rel)
            trained_items.append(
                {
                    "kind": "trained_model",
                    "model_id": None,
                    "name": p.name,
                    "repo_path": rel,
                    "cached_locally": True,
                    "size_bytes": int(p.stat().st_size),
                    "gate_certified": False,
                    "precision": "FP32",
                }
            )

        train_runs_dir = self.repo_root / "models" / "training"
        for p in _iter_files_fast(train_runs_dir, {".pt", ".csv", ".yaml", ".png", ".jpg"}):
            rel = self._rel_posix(p)
            if rel in seen_weights:
                continue
            trained_items.append(
                {
                    "kind": "training_artifact",
                    "name": p.name,
                    "repo_path": rel,
                    "folder": p.parent.relative_to(self.repo_root).as_posix(),
                    "size_bytes": int(p.stat().st_size),
                }
            )

        return {
            "raw_videos": raw_items,
            "train_data": split_buckets["train_data"],
            "val_data": split_buckets["val_data"],
            "test_data": split_buckets["test_data"],
            "pretrained_models": pretrained_items,
            "trained_models": trained_items,
        }

    def _get_index(
        self, db_models: list[dict[str, Any]] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        now = time.monotonic()
        with self._lock:
            if (
                db_models is None
                and self._cached_index is not None
                and (now - self._cached_at) < self.cache_ttl_s
            ):
                return self._cached_index
        built = self._build_index(db_models=db_models)
        if db_models is None:
            with self._lock:
                self._cached_index = built
                self._cached_at = now
        return built

    def get_summary_counts(
        self, db_models: list[dict[str, Any]] | None = None
    ) -> dict[str, int]:
        idx = self._get_index(db_models=db_models)
        return {cat: len(idx.get(cat, [])) for cat in VALID_VAULT_CATEGORIES}

    def list_assets(
        self,
        category: str = "raw_videos",
        *,
        page: int = 1,
        per_page: int = 24,
        q: str = "",
        db_models: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return paginated items + category summary counts in `< 15 ms`."""
        cat = str(category or "raw_videos").strip()
        if cat not in VALID_VAULT_CATEGORIES:
            raise ConfigValidationError(
                f"Unknown vault category {cat!r}; expected {VALID_VAULT_CATEGORIES}."
            )

        idx = self._get_index(db_models=db_models)
        summary = {c: len(idx.get(c, [])) for c in VALID_VAULT_CATEGORIES}
        all_items = idx[cat]

        q_norm = str(q or "").strip().lower()
        if q_norm:
            all_items = [
                it
                for it in all_items
                if q_norm in it.get("name", "").lower()
                or q_norm in it.get("repo_path", "").lower()
                or q_norm in str(it.get("dataset_tier", "")).lower()
            ]

        safe_per_page = max(1, min(100, int(per_page)))
        safe_page = max(1, int(page))
        total = len(all_items)
        offset = (safe_page - 1) * safe_per_page
        sliced = all_items[offset : offset + safe_per_page]

        c6_meta = self._load_campus6_meta() if cat in {"train_data", "val_data", "test_data"} else {}
        hydrated: list[dict[str, Any]] = []
        for raw_item in sliced:
            item = {k: v for k, v in raw_item.items() if not k.startswith("_")}
            lbl_path: Path | None = raw_item.get("_label_path")
            if lbl_path is not None:
                m_entry = c6_meta.get(item["name"]) or {}
                item["box_count"] = (
                    int(m_entry["box_count"])
                    if "box_count" in m_entry
                    else _count_nonempty_lines(lbl_path)
                )
                item["condition"] = m_entry.get("condition", "day")
                item["is_hard_negative"] = bool(m_entry.get("is_hard_negative", False))
            if item.get("kind") in {"video", "image"}:
                item["media_url"] = f"/api/vault/media?path={item['repo_path']}"
            hydrated.append(item)

        return {
            "category": cat,
            "page": safe_page,
            "per_page": safe_per_page,
            "total": total,
            "total_pages": max(1, (total + safe_per_page - 1) // safe_per_page),
            "summary": summary,
            "items": hydrated,
        }

    def save_uploaded_video(
        self,
        stream: BinaryIO,
        filename: str,
        *,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Atomically save & OpenCV-verify an uploaded video into `data/raw/uploads/<YYYY-MM-DD>/`."""
        raw_name = os.path.basename(str(filename or "").strip())
        if not raw_name:
            raise ConfigValidationError("Uploaded video filename must not be empty.")

        stem, ext = os.path.splitext(raw_name)
        ext_low = ext.lower()
        if ext_low not in _VIDEO_EXTS:
            raise ConfigValidationError(
                f"Unsupported video extension {ext!r}; allowed: {sorted(_VIDEO_EXTS)}."
            )

        safe_stem = _SAFE_STEM_RE.sub("_", stem).strip("_")[:48] or "clip"
        now_utc = datetime.now(timezone.utc)
        day_dir = self.repo_root / "data" / "raw" / "uploads" / now_utc.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)

        ts_prefix = now_utc.strftime("%H%M%S")
        short_tok = secrets.token_hex(2)
        final_name = f"{ts_prefix}_{safe_stem}_{short_tok}{ext_low}"
        tmp_path = day_dir / f"._tmp_{short_tok}_{final_name}"
        final_path = day_dir / final_name

        written = 0
        try:
            with tmp_path.open("wb") as out_f:
                while True:
                    chunk = stream.read(1024 * 256)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise ConfigValidationError(
                            f"Uploaded video exceeds maximum size ({max_bytes // (1024 * 1024)} MB)."
                        )
                    out_f.write(chunk)

            if written == 0:
                raise ConfigValidationError("Uploaded video file is empty.")

            clip_meta = probe_video_clip(tmp_path)
            os.replace(tmp_path, final_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            final_path.unlink(missing_ok=True)
            raise

        self.invalidate_cache()
        rel_posix = self._rel_posix(final_path)
        return {
            "status": "uploaded",
            "name": final_name,
            "repo_path": rel_posix,
            "media_url": f"/api/vault/media?path={rel_posix}",
            "sha256": clip_meta["sha256"],
            "width": clip_meta["width"],
            "height": clip_meta["height"],
            "fps": clip_meta["fps"],
            "duration_s": clip_meta["duration_s"],
            "frame_count": clip_meta["frame_count"],
            "size_bytes": written,
        }


def probe_video_clip(video_path: Path) -> dict[str, Any]:
    """Validate an on-disk video stream with OpenCV and compute SHA-256 + FPS metadata."""
    p = Path(video_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Video clip not found: {p}")

    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)

    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened() or not cap.grab():
            raise ConfigValidationError(
                "Uploaded file is not a valid readable video stream."
            )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    finally:
        cap.release()

    fps = round(raw_fps if 0.0 < raw_fps <= 240.0 else 25.0, 2)
    duration_s = round(frame_count / fps, 3) if fps > 0 else 0.0
    return {
        "sha256": h.hexdigest(),
        "width": max(1, width),
        "height": max(1, height),
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "size_bytes": int(p.stat().st_size),
    }

