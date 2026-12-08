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
from urllib.parse import quote

import cv2

from video_analytics.capture.video_source import VALID_VIDEO_FILE_EXTS
from video_analytics.common.config import ConfigValidationError, VALID_YOLO_SCALES
from video_analytics.common.paths import ProjectPaths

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
_VLC_STAMP_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})-(?P<h>\d{2})h(?P<m>\d{2})m(?P<s>\d{2})s",
    re.IGNORECASE,
)
_FRAME_NUM_RE = re.compile(r"_(f\d{4,6})(?:_syn_(night|fog|rain))?$", re.IGNORECASE)


def format_vault_display_label(name: str, kind: str = "video") -> str:
    """Return a concise, distinguishing title for vault cards (full path remains in tooltip)."""
    stem = Path(name).stem
    m = _VLC_STAMP_RE.search(stem)
    if m:
        return f"{m.group('date')} · {m.group('h')}:{m.group('m')}:{m.group('s')}"
    if kind == "image":
        fm = _FRAME_NUM_RE.search(stem)
        if fm:
            syn = f" · {fm.group(2)}" if fm.group(2) else ""
            return f"{fm.group(1)}{syn}"
    return stem if len(stem) <= 32 else f"{stem[:29]}..."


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

    def __init__(
        self,
        *,
        repo_root: Path,
        cache_ttl_s: float = 15.0,
        paths: ProjectPaths | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.paths = paths or ProjectPaths(self.repo_root)
        self.cache_ttl_s = float(cache_ttl_s)
        self._lock = threading.Lock()
        self._cached_at: float = 0.0
        self._cached_index: dict[str, list[dict[str, Any]]] | None = None
        self._thumb_dir = self.paths.interim_dir / "vault_thumbs"

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cached_index = None
            self._cached_at = 0.0

    def _rel_posix(self, p: Path) -> str:
        lex = Path(os.path.abspath(p))
        if lex.is_relative_to(self.repo_root):
            return lex.relative_to(self.repo_root).as_posix()
        return p.resolve().relative_to(self.repo_root).as_posix()

    def resolve_media_file(self, rel_path: str) -> Path:
        """Validate `rel_path` strictly inside allowlisted `data/` or configured media folders."""
        clean = str(rel_path or "").strip().replace("\\", "/")
        if not clean or clean.startswith("/") or ".." in clean.split("/"):
            raise ConfigValidationError(f"Unsafe media path: {rel_path!r}")
        allowed_prefixes = self.paths.media_prefixes()
        if not any(clean.startswith(pref) for pref in allowed_prefixes):
            raise ConfigValidationError(
                f"Media path {clean!r} is outside allowed data directories."
            )

        resolved = (self.repo_root / clean).resolve()
        try:
            norm_rel = resolved.relative_to(self.repo_root).as_posix()
            if not any(norm_rel.startswith(pref) for pref in allowed_prefixes):
                raise ConfigValidationError("Media path escapes allowed data prefix.")
        except ValueError as exc:
            configured_root_matches = any(
                clean.startswith(pref)
                and resolved.is_relative_to((self.repo_root / pref.rstrip("/")).resolve())
                for pref in allowed_prefixes
            )
            if not configured_root_matches:
                raise ConfigValidationError("Media path escapes repository root.") from exc
            norm_rel = clean

        if resolved.name.startswith(".") or resolved.suffix.lower() not in _ALLOWED_MEDIA_EXTS:
            raise ConfigValidationError(
                f"Unsupported media file type: {resolved.suffix!r}"
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"Media file not found: {norm_rel}")
        return resolved

    def _load_campus6_meta(self) -> dict[str, Any]:
        meta_file = self.paths.active_dataset_dir / "annotations_meta.json"
        if meta_file.is_file():
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("frames"), dict):
                    return data["frames"]
            except Exception:
                pass
        return {}

    def _read_split_entries(self, split_name: str) -> list[Path]:
        sp_file = self.paths.split_path(split_name)
        if not sp_file.is_file():
            return []
        paths: list[Path] = []
        allowed_roots = self.paths.allowed_media_roots()
        for raw_ln in sp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            cand = self.repo_root / ln
            p = cand.resolve()
            if not any(p.is_relative_to(root) for root in allowed_roots):
                continue
            if p.is_file():
                paths.append(cand if cand.is_file() else p)
        return paths

    def _build_index(
        self, db_models: list[dict[str, Any]] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Build lightweight file entry descriptors across all 6 categories."""
        # 1. Raw Videos (`uploads` newest first + configured `video_records` dirs)
        uploads_dir = self.paths.raw_uploads_dir
        upload_vids = sorted(
            _iter_files_fast(uploads_dir, _VIDEO_EXTS),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        record_vids: list[Path] = []
        for rec_dir in self.paths.raw_videos_dirs:
            record_vids.extend(_iter_files_fast(rec_dir, _VIDEO_EXTS))

        raw_items: list[dict[str, Any]] = []
        seen_raw_paths: set[str] = set()
        for grp, paths_list in (("upload", upload_vids), ("cctv_record", record_vids)):
            for p in paths_list:
                st = p.stat()
                rel = self._rel_posix(p)
                if rel in seen_raw_paths:
                    continue
                seen_raw_paths.add(rel)
                raw_items.append(
                    {
                        "kind": "video",
                        "name": p.name,
                        "repo_path": rel,
                        "folder": self._rel_posix(p.parent),
                        "source_group": grp,
                        "size_bytes": int(st.st_size),
                        "modified_utc": datetime.fromtimestamp(
                            st.st_mtime, tz=timezone.utc
                        ).isoformat(),
                    }
                )

        # 2–4. Train / Val / Test Data (active dataset splits + legacy crops + tracking_gt)
        split_buckets: dict[str, list[dict[str, Any]]] = {
            "train_data": [],
            "val_data": [],
            "test_data": [],
        }
        dataset_tier = self.paths.active_dataset_dir.name or "campus6"
        labels_dir = self.paths.dataset_labels_dir
        legacy_crops_base = self.paths.data_dir / "raw" / "legacy_classification_crops"
        for sp_short, bucket_key in (
            ("train", "train_data"),
            ("val", "val_data"),
            ("test", "test_data"),
        ):
            for p in self._read_split_entries(sp_short):
                rel = self._rel_posix(p)
                lbl = labels_dir / f"{p.stem}.txt"
                split_buckets[bucket_key].append(
                    {
                        "kind": "image",
                        "name": p.name,
                        "repo_path": rel,
                        "dataset_tier": dataset_tier,
                        "split": sp_short,
                        "_label_path": lbl,
                    }
                )
            leg_dir = legacy_crops_base / sp_short / "images"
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

        trk_gt_dir = self.paths.tracking_gt_dir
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
        weights_dir = self.paths.weights_dir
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
        web_sup_dir = self.paths.data_dir / "raw" / "web_supplement"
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

        train_runs_dir = self.paths.training_dir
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

    def _get_fs_index(self) -> dict[str, list[dict[str, Any]]]:
        """Return cached filesystem vault index (`15s` TTL, decoupled from DB overlay)."""
        now = time.monotonic()
        with self._lock:
            if (
                self._cached_index is not None
                and (now - self._cached_at) < self.cache_ttl_s
            ):
                return self._cached_index
        built = self._build_index(db_models=None)
        with self._lock:
            self._cached_index = built
            self._cached_at = now
        return built

    def _overlay_trained_models(
        self,
        fs_trained: list[dict[str, Any]],
        db_models: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        if not db_models:
            return fs_trained
        merged: list[dict[str, Any]] = []
        seen_weights: set[str] = {f"models/weights/{sc}.pt" for sc in VALID_YOLO_SCALES}
        for dm in db_models:
            wp = str(dm.get("weights_path") or "")
            w_abs = (self.repo_root / wp).resolve() if wp else None
            exists_on_disk = bool(w_abs and w_abs.is_file())
            if wp:
                seen_weights.add(wp)
            merged.append(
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
        for item in fs_trained:
            if item.get("repo_path") in seen_weights and item.get("kind") == "trained_model":
                continue
            merged.append(item)
        return merged

    def _get_index(
        self, db_models: list[dict[str, Any]] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        fs_idx = self._get_fs_index()
        if not db_models:
            return fs_idx
        return {
            **fs_idx,
            "trained_models": self._overlay_trained_models(fs_idx["trained_models"], db_models),
        }

    def get_or_create_thumbnail(
        self, rel_path: str, *, max_width: int = 320
    ) -> Path:
        """Generate and disk-cache a `max_width` JPEG thumbnail under `data/interim/vault_thumbs/`."""
        src = self.resolve_media_file(rel_path)
        st = src.stat()
        safe_w = max(80, min(640, int(max_width)))
        norm_rel = str(rel_path or "").strip().replace("\\", "/")
        key = hashlib.sha1(
            f"{norm_rel}|{st.st_mtime_ns}|{st.st_size}|{safe_w}".encode("utf-8")
        ).hexdigest()
        self._thumb_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._thumb_dir / f"{key}.jpg"
        if out_path.is_file() and out_path.stat().st_size > 0:
            return out_path

        frame = None
        ext = src.suffix.lower()
        if ext in _VIDEO_EXTS:
            cap = cv2.VideoCapture(str(src))
            try:
                if cap.isOpened():
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    target_idx = min(15, max(0, total_frames // 4)) if total_frames > 1 else 0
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

        if frame is None:
            raise FileNotFoundError(f"Unable to decode media preview: {norm_rel}")

        h, w = frame.shape[:2]
        if w > safe_w:
            new_h = max(1, int(round(h * (safe_w / float(w)))))
            frame = cv2.resize(frame, (safe_w, new_h), interpolation=cv2.INTER_AREA)

        ok_enc, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        )
        if not ok_enc:
            raise RuntimeError(f"Failed to encode JPEG thumbnail for {norm_rel}")

        tmp_path = self._thumb_dir / f"._tmp_{key}_{secrets.token_hex(4)}.jpg"
        try:
            tmp_path.write_bytes(encoded.tobytes())
            tmp_path.replace(out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return out_path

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
        tier: str = "all",
        db_models: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return paginated items + category/tier summary counts in `< 15 ms`."""
        cat = str(category or "raw_videos").strip()
        if cat not in VALID_VAULT_CATEGORIES:
            raise ConfigValidationError(
                f"Unknown vault category {cat!r}; expected {VALID_VAULT_CATEGORIES}."
            )

        idx = self._get_index(db_models=db_models)
        summary = {c: len(idx.get(c, [])) for c in VALID_VAULT_CATEGORIES}
        cat_items = idx[cat]

        tier_counts: dict[str, int] = {}
        for it in cat_items:
            t_key = str(it.get("dataset_tier") or "")
            if t_key:
                tier_counts[t_key] = tier_counts.get(t_key, 0) + 1

        tier_norm = str(tier or "all").strip().lower()
        all_items = cat_items
        if tier_norm and tier_norm != "all":
            all_items = [
                it for it in all_items if str(it.get("dataset_tier") or "").lower() == tier_norm
            ]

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
            item["display_label"] = format_vault_display_label(
                str(item.get("name") or ""), str(item.get("kind") or "")
            )
            if item.get("kind") in {"video", "image"}:
                enc_path = quote(str(item["repo_path"]), safe="/")
                item["media_url"] = f"/api/vault/media?path={enc_path}"
                item["thumb_url"] = f"/api/vault/thumb?path={enc_path}"
            hydrated.append(item)

        return {
            "category": cat,
            "tier": tier_norm or "all",
            "tier_counts": tier_counts,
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
        day_dir = self.paths.raw_uploads_dir / now_utc.strftime("%Y-%m-%d")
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


_VIDEO_HEADER_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_VIDEO_HEADER_LOCK = threading.Lock()


def probe_video_header(video_path: Path) -> dict[str, Any]:
    """Fast cached OpenCV header probe returning `(width, height, fps, frame_count, duration_s)` without full-file hashing."""
    p = Path(video_path).resolve()
    st = p.stat()
    key = (str(p), int(st.st_mtime_ns), int(st.st_size))
    with _VIDEO_HEADER_LOCK:
        cached = _VIDEO_HEADER_CACHE.get(key)
    if cached is not None:
        return dict(cached)

    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise ConfigValidationError(f"OpenCV could not open video clip: {p.name}")
        width = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280))
        height = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    finally:
        cap.release()

    fps = round(raw_fps if 0.0 < raw_fps <= 240.0 else 25.0, 2)
    meta = {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": round(frame_count / fps, 3) if fps > 0 else 0.0,
    }
    with _VIDEO_HEADER_LOCK:
        if len(_VIDEO_HEADER_CACHE) > 512:
            _VIDEO_HEADER_CACHE.clear()
        _VIDEO_HEADER_CACHE[key] = meta
    return dict(meta)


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

