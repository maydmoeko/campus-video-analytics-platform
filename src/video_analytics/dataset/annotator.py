"""In-App COCO-Assisted CCTV Frame Extraction & Annotation Studio Service (`[REQ-CVA-17]`).

Provides the backend workflow for `/annotate` (`Admin`-only):
  1. `extract_clip_batch`: Samples frames from repo-local CCTV `.mp4` clips at
     `stride = max(1, round(native_fps / sample_fps))` using `cap.grab()` skipping,
     generating session-grouped provenance filenames (`<cam>_<YYYYMMDD>_<clip>_<cond>_f<NNNNNN>.jpg`).
  2. `auto_label_frames`: Runs `FP32` (`half=False`) pretrained COCO YOLOv8 (`n`/`s`/`m`),
     filtering and remapping COCO `{0,1,2,3,5,7} -> Campus6 {0..5}` as normalized `[0,1]` draft boxes.
  3. `save_frame_annotations`: Validates class IDs (`0..5`) and normalized coordinates, persists
     YOLO `.txt` files (supporting zero-byte `.txt` Hard-Negative shadow/reflection frames), and
     tracks environmental condition tags in `annotations_meta.json`.
  4. `finalize_splits_and_profile`: Rebuilds leakage-free `64/20/16` session splits, `data.yaml`,
     and the 6-Point Dataset Health Profile (`profile_report.json` + `profile_report.md`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
from typing import Any, BinaryIO, Sequence
import zipfile

import cv2

from video_analytics.capture.video_source import (
    FramePacket,
    OpenCVVideoSource,
    VALID_VIDEO_FILE_EXTS,
    parse_capture_target,
)
from video_analytics.common.config import (
    ConfigValidationError,
    EXPECTED_CAMPUS_CLASSES,
    VALID_YOLO_SCALES,
    load_model_config,
)
from video_analytics.common.paths import ProjectPaths
from video_analytics.dataset.curation import (
    build_segment_split_plan,
    infer_condition_tag,
    profile_dataset,
    render_profile_markdown,
    validate_split_anti_leakage,
)
from video_analytics.dataset.cvat_bridge import import_cvat_yolo_zip
from video_analytics.dataset.vault import format_vault_display_label
from video_analytics.detection.yolo_detector import DetectorProtocol, YOLODetector

VALID_ANNOTATION_CONDITIONS: tuple[str, ...] = (
    "day",
    "low_light",
    "night",
    "glare",
    "shadow_reflection",
    "rain",
    "crowded",
)
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_DATE_RE = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")
_VLC_REC_RE = re.compile(
    r"vlc-record-(?P<yyyy>\d{4})-(?P<mm>\d{2})-(?P<dd>\d{2})-(?P<time>\d{2}h\d{2}m\d{2}s)"
)
_ALNUM_RE = re.compile(r"[^A-Za-z0-9]+")


def _derive_date_and_clip_token(
    rel_posix: str,
    video_file: Path,
    *,
    clip_id: int | None = None,
) -> tuple[str, str]:
    """Build collision-free alphanumeric `(YYYYMMDD, clip_tok)` compatible with `_CLIP_GROUP_RE`."""
    vlc_match = _VLC_REC_RE.search(video_file.stem)
    if vlc_match:
        date_tok = f"{vlc_match.group('yyyy')}{vlc_match.group('mm')}{vlc_match.group('dd')}"
        base_tok = vlc_match.group("time")
    else:
        date_match = _DATE_RE.search(rel_posix)
        if date_match:
            date_tok = "".join(date_match.groups())
        else:
            date_tok = datetime.now(timezone.utc).strftime("%Y%m%d")
        base_tok = _ALNUM_RE.sub("", video_file.stem)[:14] or "clip"

    digest = hashlib.sha1(rel_posix.encode("utf-8")).hexdigest()[:4]
    prefix = f"c{int(clip_id)}" if clip_id is not None else ""
    clip_tok = _ALNUM_RE.sub("", f"{prefix}{base_tok}{digest}")[:24] or f"clip{digest}"
    return date_tok, clip_tok


def _sanitize_image_name(image_name: str) -> str:
    clean = str(image_name or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ConfigValidationError(f"Unsafe image filename: {image_name!r}")
    ext = Path(clean).suffix.lower()
    if ext not in _IMAGE_EXTS:
        raise ConfigValidationError(f"Unsupported image extension in {image_name!r}")
    return clean


def _normalize_condition(raw_cond: str | None) -> str:
    cond = str(raw_cond or "day").strip().lower()
    if cond not in VALID_ANNOTATION_CONDITIONS:
        raise ConfigValidationError(
            f"Unsupported condition {raw_cond!r}; expected one of {VALID_ANNOTATION_CONDITIONS}."
        )
    return cond


class AnnotationStudioService:
    """Manages FPS-aware CCTV frame sampling, COCO pre-labeling, and Campus6 `.txt` labels."""

    def __init__(
        self,
        *,
        repo_root: Path,
        dataset_rel_dir: str | None = None,
        pre_annotator_override: DetectorProtocol | None = None,
        capture_source_factory: Callable[[str], Iterable[FramePacket]] | None = None,
        paths: ProjectPaths | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.paths = paths or ProjectPaths(self.repo_root)
        if dataset_rel_dir is not None:
            self.dataset_rel_dir = dataset_rel_dir.strip("/")
            self.dataset_dir = self.repo_root / self.dataset_rel_dir
            self.images_dir = self.dataset_dir / "images"
            self.labels_dir = self.dataset_dir / "labels"
            self.splits_dir = self.dataset_dir / "splits"
            self.dataset_yaml_path = self.dataset_dir / "data.yaml"
            self._uses_env_active_dataset = (
                self.dataset_dir.resolve() == self.paths.active_dataset_dir.resolve()
            )
        else:
            self.dataset_rel_dir = self.paths.active_dataset_rel
            self.dataset_dir = self.paths.active_dataset_dir
            self.images_dir = self.paths.dataset_images_dir
            self.labels_dir = self.paths.dataset_labels_dir
            self.splits_dir = self.paths.dataset_splits_dir
            self.dataset_yaml_path = self.paths.dataset_yaml
            self._uses_env_active_dataset = True
        self.meta_path = self.dataset_dir / "annotations_meta.json"
        self._pre_annotator_override = pre_annotator_override
        self._capture_source_factory = capture_source_factory
        self._cached_detectors: dict[tuple[str, float], YOLODetector] = {}

    def _split_file(self, split_name: str) -> Path:
        if self._uses_env_active_dataset:
            return self.paths.split_path(split_name)
        return self.splits_dir / f"{split_name}.txt"

    def _ensure_dirs(self) -> None:
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.splits_dir.mkdir(parents=True, exist_ok=True)
        for sp_name in ("train", "val", "test"):
            self._split_file(sp_name).parent.mkdir(parents=True, exist_ok=True)

    def load_metadata(self) -> dict[str, Any]:
        if self.meta_path.is_file():
            try:
                data = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("frames"), dict):
                    return data
            except Exception:
                pass
        return {"frames": {}}

    def _save_metadata(self, meta: dict[str, Any]) -> None:
        self._ensure_dirs()
        self.meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _resolve_repo_video(self, video_rel_path: str) -> tuple[Path, str]:
        raw = str(video_rel_path or "").strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ":" in raw or ".." in Path(raw).parts:
            raise ConfigValidationError("video_path must be a safe repository-relative path.")
        cand = self.repo_root / raw
        resolved = cand.resolve()
        try:
            rel_posix = resolved.relative_to(self.repo_root).as_posix()
        except ValueError as exc:
            media_prefixes = self.paths.media_prefixes()
            allowed_match = any(
                raw.startswith(pref) and resolved.is_relative_to(ar)
                for pref in media_prefixes
                for ar in self.paths.allowed_media_roots()
            )
            if not allowed_match:
                raise ConfigValidationError(
                    "CCTV video path must reside inside the repository directory."
                ) from exc
            rel_posix = raw
        if not resolved.is_file():
            raise FileNotFoundError(f"CCTV video file not found: {rel_posix}")
        if resolved.suffix.lower() not in VALID_VIDEO_FILE_EXTS:
            raise ConfigValidationError(
                f"Unsupported video extension {resolved.suffix!r}; expected {VALID_VIDEO_FILE_EXTS}."
            )
        return resolved, rel_posix

    def probe_clip_info(self, video_rel_path: str) -> dict[str, Any]:
        """Lightweight OpenCV header probe returning real clip FPS, resolution, and duration (`[REQ-015-04]`)."""
        video_file, rel_posix = self._resolve_repo_video(video_rel_path)
        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            cap.release()
            raise ConfigValidationError(f"OpenCV could not open video clip: {rel_posix}")
        try:
            detected_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps = round(detected_fps if 0.0 < detected_fps <= 240.0 else 25.0, 2)
            width = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280))
            height = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720))
            frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        finally:
            cap.release()
        duration_s = round(frame_count / fps, 2) if fps > 0 else 0.0
        meta_frames = self.load_metadata().get("frames", {})
        extracted_for_clip = sum(
            1
            for item in meta_frames.values()
            if str(item.get("source_video") or "") == rel_posix
        )
        return {
            "video_path": rel_posix,
            "name": video_file.name,
            "folder": Path(rel_posix).parent.as_posix(),
            "fps": fps,
            "native_fps": fps,
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "duration_s": duration_s,
            "extracted_frames": extracted_for_clip,
            "extracted_frames_count": extracted_for_clip,
        }

    def extract_clips_batch(
        self,
        video_rel_paths: Sequence[str],
        *,
        native_fps: float | None = None,
        sample_fps: float = 2.0,
        camera_prefix: str = "gateA",
        condition: str = "day",
        lighting_bucket: str | None = None,
        time_of_day_subtag: str | None = None,
        jpeg_quality: int = 95,
        max_extracted_per_clip: int = 250,
    ) -> dict[str, Any]:
        """Sample frames across one or more `Source Clip` paths (`[REQ-015-04]`)."""
        cleaned = [str(p or "").strip() for p in video_rel_paths if str(p or "").strip()]
        if not cleaned:
            raise ConfigValidationError("Select at least one Source Clip to extract frames.")
        deduped: list[str] = []
        for p in cleaned:
            if p not in deduped:
                deduped.append(p)

        clip_results: list[dict[str, Any]] = []
        all_extracted: list[str] = []
        for rel_p in deduped:
            res = self.extract_clip_batch(
                rel_p,
                native_fps=native_fps,
                sample_fps=sample_fps,
                camera_prefix=camera_prefix,
                condition=condition,
                lighting_bucket=lighting_bucket,
                time_of_day_subtag=time_of_day_subtag,
                jpeg_quality=jpeg_quality,
                max_extracted=max_extracted_per_clip,
            )
            clip_results.append(res)
            all_extracted.extend(res["extracted_images"])

        first = clip_results[0]
        return {
            "video_path": first["video_path"],
            "video_paths": [r["video_path"] for r in clip_results],
            "clip_count": len(clip_results),
            "clips_processed": len(clip_results),
            "native_fps": first["native_fps"],
            "sample_fps": round(float(sample_fps), 2),
            "stride": first["stride"],
            "condition": first["condition"],
            "extracted_count": len(all_extracted),
            "extracted_images": all_extracted,
            "timestamp_warning_count": sum(
                int(result.get("timestamp_warning_count") or 0) for result in clip_results
            ),
            "clips": clip_results,
            "clip_results": clip_results,
        }

    extract_multiple_clips = extract_clips_batch

    def build_source_clip_catalog(
        self,
        clip_rel_paths: Sequence[str],
        *,
        db_clips_by_path: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build grouped, human-readable `Source Clip` metadata with probed FPS & extracted frame counts (`[REQ-015-04]`)."""
        meta_frames = self.load_metadata().get("frames", {})
        extracted_counts: dict[str, int] = {}
        for f_name, f_meta in meta_frames.items():
            if not (self.images_dir / str(f_name)).is_file():
                continue
            src_v = str((f_meta or {}).get("source_video") or "").replace("\\", "/")
            if src_v:
                extracted_counts[src_v] = extracted_counts.get(src_v, 0) + 1

        catalog: list[dict[str, Any]] = []
        db_lookup = db_clips_by_path or {}
        for raw_rel in clip_rel_paths:
            rel_posix = str(raw_rel or "").strip().replace("\\", "/")
            if not rel_posix:
                continue
            p = Path(rel_posix)
            folder = p.parent.as_posix()
            folder_badge = p.parent.name or folder
            db_row = db_lookup.get(rel_posix)
            fps: float | None = None
            width: int | None = None
            height: int | None = None
            duration_s: float | None = None
            frame_count: int | None = None
            if db_row:
                fps = float(db_row.get("fps") or 0.0) or None
                width = int(db_row.get("width") or 0) or None
                height = int(db_row.get("height") or 0) or None
                duration_s = (
                    float(db_row["duration_s"])
                    if db_row.get("duration_s") is not None
                    else None
                )
                frame_count = (
                    int(db_row["frame_count"])
                    if db_row.get("frame_count") is not None
                    else None
                )
            else:
                try:
                    probed = self.probe_clip_info(rel_posix)
                    fps = probed["native_fps"]
                    width = probed["width"]
                    height = probed["height"]
                    duration_s = probed["duration_s"]
                    frame_count = probed["frame_count"]
                except Exception:
                    pass

            ext_cnt = extracted_counts.get(rel_posix, 0)
            disp = format_vault_display_label(p.name, "video")
            meta_parts: list[str] = []
            if fps:
                meta_parts.append(f"{fps:g} fps")
            if duration_s is not None and duration_s > 0:
                meta_parts.append(f"{duration_s:.1f}s")
            if width and height:
                meta_parts.append(f"{width}×{height}")
            if ext_cnt > 0:
                meta_parts.append(f"{ext_cnt} frames")
            option_label = (
                f"{disp} ({' · '.join(meta_parts)})" if meta_parts else disp
            )
            catalog.append(
                {
                    "repo_path": rel_posix,
                    "name": p.name,
                    "display_label": disp,
                    "option_label": option_label,
                    "folder": folder,
                    "group_label": folder_badge,
                    "fps": fps,
                    "width": width,
                    "height": height,
                    "duration_s": duration_s,
                    "frame_count": frame_count,
                    "extracted_frames_count": ext_cnt,
                }
            )
        return catalog

    def extract_clip_batch(
        self,
        video_rel_path: str,
        *,
        native_fps: float | None = None,
        sample_fps: float = 2.0,
        camera_prefix: str = "gateA",
        condition: str = "day",
        lighting_bucket: str | None = None,
        time_of_day_subtag: str | None = None,
        jpeg_quality: int = 95,
        max_extracted: int = 250,
        clip_id: int | None = None,
    ) -> dict[str, Any]:
        """Sample frames from a CCTV `.mp4` clip at `stride = max(1, round(native_fps / sample_fps))`."""
        video_file, rel_posix = self._resolve_repo_video(video_rel_path)
        norm_cond = _normalize_condition(condition)
        # Legacy condition tags such as ``night`` remain valid environmental
        # metadata, while the lighting taxonomy uses only the two primary
        # buckets. Map legacy dark-condition tags to the new bucket here.
        default_lighting = "low_light" if norm_cond in {"night", "low_light", "twilight"} else "day"
        norm_lighting = str(lighting_bucket or default_lighting).strip().lower()
        if norm_lighting not in {"day", "low_light"}:
            raise ConfigValidationError("lighting_bucket must be 'day' or 'low_light'.")
        norm_subtag = str(time_of_day_subtag or "").strip().lower() or None
        if norm_subtag not in {None, "afternoon"}:
            raise ConfigValidationError("time_of_day_subtag must be empty or 'afternoon'.")
        if sample_fps <= 0.0:
            raise ConfigValidationError(f"sample_fps must be > 0, got {sample_fps}")

        safe_cam = _ALNUM_RE.sub("", camera_prefix.strip()) or "gateA"
        date_tok, clip_tok = _derive_date_and_clip_token(
            rel_posix,
            video_file,
            clip_id=clip_id,
        )
        stable_clip_id = "clip_" + hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:16]

        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            cap.release()
            raise ConfigValidationError(f"OpenCV could not open video clip: {rel_posix}")

        try:
            detected_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            eff_native_fps = (
                float(native_fps)
                if native_fps is not None and float(native_fps) > 0.0
                else (detected_fps if 0.0 < detected_fps <= 240.0 else 25.0)
            )
            stride = max(1, int(round(eff_native_fps / float(sample_fps))))
            frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
            clip_duration_s = (
                frame_count / eff_native_fps if frame_count > 0 and eff_native_fps > 0 else None
            )

            self._ensure_dirs()
            meta = self.load_metadata()
            frames_meta = meta.setdefault("frames", {})

            extracted_names: list[str] = []
            frame_idx = 0
            now_iso = datetime.now(timezone.utc).isoformat()

            while len(extracted_names) < max_extracted:
                grabbed = cap.grab()
                if not grabbed:
                    break
                if frame_idx % stride == 0:
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        break
                    h, w = frame.shape[:2]
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    calculated_t_sec = frame_idx / eff_native_fps
                    if pos_msec >= 0.0 and pos_msec > 0.0:
                        t_sec = pos_msec / 1000.0
                        timestamp_source = "cap_pos_msec"
                    else:
                        t_sec = calculated_t_sec
                        timestamp_source = "frame_index_over_native_fps"
                    timestamp_delta_s = abs(t_sec - calculated_t_sec)
                    fname = f"{safe_cam}_{date_tok}_{clip_tok}_{norm_cond}_f{frame_idx:06d}.jpg"
                    dst_img = self.images_dir / fname
                    cv2.imwrite(
                        str(dst_img),
                        frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                    )
                    # Do NOT create premature 0-byte .txt files (`[REQ-RCA-03]`):
                    # blank .txt files are reserved for verified Hard-Negative saves only.

                    existing = frames_meta.get(fname) or {}
                    frames_meta[fname] = {
                        **existing,
                        "condition": existing.get("condition", norm_cond),
                        "lighting_bucket": norm_lighting,
                        "time_of_day_subtag": norm_subtag,
                        "is_hard_negative": bool(existing.get("is_hard_negative", False)),
                        "annotated": bool(existing.get("annotated", False)),
                        "box_count": int(existing.get("box_count", 0)),
                        "width": int(w),
                        "height": int(h),
                        "native_fps": round(eff_native_fps, 2),
                        "sample_fps": round(float(sample_fps), 2),
                        "frame_index": int(frame_idx),
                        "t_sec": round(float(t_sec), 6),
                        "timestamp_source": timestamp_source,
                        "timestamp_delta_s": round(timestamp_delta_s, 6),
                        "timestamp_warning": timestamp_delta_s > 0.05,
                        "clip_duration_s": round(clip_duration_s, 6) if clip_duration_s else None,
                        "clip_id": stable_clip_id,
                        "source_video": rel_posix,
                        "updated_at_utc": now_iso,
                    }
                    extracted_names.append(fname)
                frame_idx += 1

            if not extracted_names:
                raise ConfigValidationError(
                    f"Selected clip produced no sampled frames: {rel_posix}"
                )
            self._save_metadata(meta)
        finally:
            cap.release()

        return {
            "video_path": rel_posix,
            "native_fps": round(eff_native_fps, 2),
            "sample_fps": round(float(sample_fps), 2),
            "stride": stride,
            "condition": norm_cond,
            "lighting_bucket": norm_lighting,
            "time_of_day_subtag": norm_subtag,
            "clip_id": stable_clip_id,
            "clip_duration_s": round(clip_duration_s, 6) if clip_duration_s else None,
            "timestamp_warning_count": sum(
                bool((meta.get("frames", {}).get(name) or {}).get("timestamp_warning"))
                for name in extracted_names
            ),
            "extracted_count": len(extracted_names),
            "extracted_images": extracted_names,
        }

    def capture_source_frames(
        self,
        source_uri: str,
        *,
        sample_fps: float = 2.0,
        max_frames: int = 15,
        camera_prefix: str = "gateA",
        condition: str = "day",
        allow_loopback_http: bool = False,
        jpeg_quality: int = 95,
    ) -> dict[str, Any]:
        """Sample frames from `webcam:N`, `rtsp://`, `http(s)://` phone stream, or repo video (`[REQ-CVA-24]`)."""
        norm_cond = _normalize_condition(condition)
        if sample_fps <= 0.0:
            raise ConfigValidationError(f"sample_fps must be > 0, got {sample_fps}")
        capped_max = max(1, min(250, int(max_frames)))

        target = parse_capture_target(
            source_uri,
            repo_root=self.repo_root,
            allow_loopback_http=allow_loopback_http,
        )
        if target.kind == "file" and self._capture_source_factory is None:
            res = self.extract_clip_batch(
                target.source_uri,
                sample_fps=sample_fps,
                camera_prefix=camera_prefix,
                condition=norm_cond,
                jpeg_quality=jpeg_quality,
                max_extracted=capped_max,
            )
            return {
                **res,
                "source_uri": target.source_uri,
                "source_kind": "file",
            }

        safe_cam = _ALNUM_RE.sub("", camera_prefix.strip()) or "gateA"
        now_utc = datetime.now(timezone.utc)
        date_tok = now_utc.strftime("%Y%m%d")
        src_digest = hashlib.sha1(
            f"{target.source_uri}:{now_utc.isoformat()}".encode("utf-8")
        ).hexdigest()[:4]
        src_tok = _ALNUM_RE.sub("", f"{target.kind}{now_utc.strftime('%H%M%S')}{src_digest}")[:24]

        if self._capture_source_factory is not None:
            src_ctx = self._capture_source_factory(target.source_uri)
        else:
            src_ctx = OpenCVVideoSource(
                target.open_arg,
                fallback_fps=20.0,
                allow_loopback_http=allow_loopback_http,
                repo_root=self.repo_root if target.kind != "file" else None,
            )

        extracted_names: list[str] = []
        self._ensure_dirs()
        meta = self.load_metadata()
        frames_meta = meta.setdefault("frames", {})
        now_iso = now_utc.isoformat()

        close_fn = getattr(src_ctx, "close", None)
        try:
            src_fps = float(getattr(src_ctx, "fps", 20.0) or 20.0)
            stride = max(1, int(round(src_fps / float(sample_fps))))
            for idx, pkt in enumerate(src_ctx):
                if len(extracted_names) >= capped_max:
                    break
                src_fps = float(getattr(src_ctx, "fps", src_fps) or src_fps)
                stride = max(1, int(round(src_fps / float(sample_fps))))
                if idx % stride != 0:
                    continue
                fname = f"{safe_cam}_{date_tok}_{src_tok}_{norm_cond}_f{idx:06d}.jpg"
                dst_img = self.images_dir / fname
                cv2.imwrite(
                    str(dst_img),
                    pkt.frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                )

                frames_meta[fname] = {
                    "condition": norm_cond,
                    "is_hard_negative": False,
                    "annotated": False,
                    "box_count": 0,
                    "width": int(pkt.width),
                    "height": int(pkt.height),
                    "native_fps": round(src_fps, 2),
                    "sample_fps": round(float(sample_fps), 2),
                    "source_video": target.source_uri,
                    "updated_at_utc": now_iso,
                }
                extracted_names.append(fname)
            self._save_metadata(meta)
        finally:
            if callable(close_fn):
                close_fn()

        return {
            "source_uri": target.source_uri,
            "source_kind": target.kind,
            "native_fps": round(src_fps, 2),
            "sample_fps": round(float(sample_fps), 2),
            "stride": stride,
            "condition": norm_cond,
            "extracted_count": len(extracted_names),
            "extracted_images": extracted_names,
        }

    @staticmethod
    def _parse_yolo_boxes(raw_text: str) -> list[dict[str, float | int | str]]:
        boxes: list[dict[str, float | int | str]] = []
        for ln in raw_text.splitlines():
            parts = ln.strip().split()
            if len(parts) != 5:
                continue
            try:
                cid = int(parts[0])
                xc, yc, bw, bh = (
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                )
            except ValueError:
                continue
            if cid in EXPECTED_CAMPUS_CLASSES:
                boxes.append(
                    {
                        "class_id": cid,
                        "class_name": EXPECTED_CAMPUS_CLASSES[cid],
                        "xc": round(xc, 6),
                        "yc": round(yc, 6),
                        "w": round(bw, 6),
                        "h": round(bh, 6),
                    }
                )
        return boxes

    def list_frames(self) -> list[dict[str, Any]]:
        """List all extracted/curated Campus6 images with current `.txt` boxes and condition tags."""
        if not self.images_dir.is_dir():
            return []

        meta_frames = self.load_metadata().get("frames", {})
        label_files = (
            {e.name for e in os.scandir(self.labels_dir) if e.is_file()}
            if self.labels_dir.is_dir()
            else set()
        )
        items: list[dict[str, Any]] = []
        for entry in sorted(os.scandir(self.images_dir), key=lambda e: e.name):
            if not entry.is_file() or Path(entry.name).suffix.lower() not in _IMAGE_EXTS:
                continue
            stem = Path(entry.name).stem
            lbl_name = f"{stem}.txt"
            raw_lbl = (
                (self.labels_dir / lbl_name).read_text(encoding="utf-8")
                if lbl_name in label_files
                else ""
            )
            boxes = self._parse_yolo_boxes(raw_lbl)
            m = meta_frames.get(entry.name) or {}
            inferred_cond = infer_condition_tag(stem)
            default_cond = (
                inferred_cond.split("+")[0]
                if inferred_cond in VALID_ANNOTATION_CONDITIONS
                else "day"
            )
            has_lbl = lbl_name in label_files
            label_source = str(
                m.get("label_source") or ("curated" if has_lbl else "unlabeled")
            ).strip().lower()
            reviewed = (
                bool(m["reviewed"])
                if "reviewed" in m
                else (has_lbl and label_source != "auto")
            )
            items.append(
                {
                    "image_name": entry.name,
                    "condition": m.get("condition", default_cond),
                    "is_hard_negative": bool(m.get("is_hard_negative", False)),
                    "annotated": bool(m.get("annotated", has_lbl)),
                    "has_label_file": has_lbl,
                    "label_source": label_source,
                    "reviewed": reviewed,
                    "box_count": len(boxes),
                    "boxes": boxes,
                    "width": m.get("width"),
                    "height": m.get("height"),
                    "source_video": m.get("source_video"),
                    "clip_id": m.get("clip_id") or m.get("source_video"),
                    "frame_index": m.get("frame_index"),
                    "t_sec": m.get("t_sec"),
                    "native_fps": m.get("native_fps"),
                    "sample_fps": m.get("sample_fps"),
                    "lighting_bucket": m.get("lighting_bucket"),
                    "time_of_day_subtag": m.get("time_of_day_subtag"),
                    "split": m.get("split"),
                    "split_group": m.get("split_group"),
                }
            )
        return items

    def resolve_image_file(self, image_name: str) -> Path:
        clean = _sanitize_image_name(image_name)
        img_path = (self.images_dir / clean).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"Frame image not found: {clean}")
        return img_path

    def _get_coco_pre_annotator(
        self, model_scale: str, conf_threshold: float
    ) -> DetectorProtocol:
        if self._pre_annotator_override is not None:
            return self._pre_annotator_override

        norm_scale = model_scale.strip().lower()
        if norm_scale.endswith(".pt"):
            norm_scale = norm_scale[:-3]
        if norm_scale not in VALID_YOLO_SCALES:
            raise ConfigValidationError(
                f"pre_annotation_model must be one of {sorted(VALID_YOLO_SCALES)}, got {model_scale!r}"
            )
        key = (norm_scale, round(float(conf_threshold), 3))
        cached = self._cached_detectors.get(key)
        if cached is not None:
            return cached

        model_yaml = self.repo_root / "configs" / "model.yaml"
        base_cfg = load_model_config(model_yaml) if model_yaml.is_file() else load_model_config()
        coco_cfg = replace(
            base_cfg,
            scale=norm_scale,
            weights_path=f"models/weights/{norm_scale}.pt",
            conf_threshold=float(conf_threshold),
            half=False,
        )
        det = YOLODetector(coco_cfg, repo_root=self.repo_root)
        self._cached_detectors[key] = det
        return det

    def auto_label_frames(
        self,
        image_names: Sequence[str],
        *,
        model_scale: str = "yolov8m",
        conf_threshold: float = 0.25,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Run `FP32` COCO pretrained YOLOv8 (`nc=80 -> Campus6 0..5`) on selected frames."""
        norm_scale = model_scale.strip().lower()
        if norm_scale.endswith(".pt"):
            norm_scale = norm_scale[:-3]
        if norm_scale not in VALID_YOLO_SCALES:
            raise ConfigValidationError(
                f"Unsupported COCO pre-annotation scale {model_scale!r}."
            )
        if not (0.01 <= float(conf_threshold) <= 0.99):
            raise ConfigValidationError("conf_threshold must be between 0.01 and 0.99.")

        detector = self._get_coco_pre_annotator(norm_scale, float(conf_threshold))
        predictions: dict[str, list[dict[str, Any]]] = {}

        for raw_name in image_names:
            img_path = self.resolve_image_file(raw_name)
            frame = cv2.imread(str(img_path))
            if frame is None:
                predictions[img_path.name] = []
                continue
            h, w = frame.shape[:2]
            if w <= 0 or h <= 0:
                predictions[img_path.name] = []
                continue

            dets = detector.detect(frame)
            frame_boxes: list[dict[str, Any]] = []
            for d in dets:
                x1 = max(0.0, min(float(w), d.bbox_xyxy[0]))
                y1 = max(0.0, min(float(h), d.bbox_xyxy[1]))
                x2 = max(0.0, min(float(w), d.bbox_xyxy[2]))
                y2 = max(0.0, min(float(h), d.bbox_xyxy[3]))
                bw = (x2 - x1) / float(w)
                bh = (y2 - y1) / float(h)
                if bw <= 1e-4 or bh <= 1e-4:
                    continue
                xc = ((x1 + x2) * 0.5) / float(w)
                yc = ((y1 + y2) * 0.5) / float(h)
                frame_boxes.append(
                    {
                        "class_id": int(d.class_id),
                        "class_name": EXPECTED_CAMPUS_CLASSES[int(d.class_id)],
                        "xc": round(xc, 6),
                        "yc": round(yc, 6),
                        "w": round(bw, 6),
                        "h": round(bh, 6),
                        "confidence": round(float(d.confidence), 4),
                    }
                )
            predictions[img_path.name] = frame_boxes

        persisted_count = 0
        if persist:
            meta_frames = self.load_metadata().get("frames", {})
            for fname, fboxes in predictions.items():
                raw_cond = (meta_frames.get(fname) or {}).get("condition")
                if not raw_cond:
                    inferred = infer_condition_tag(Path(fname).stem).split("+")[0]
                    raw_cond = (
                        inferred if inferred in VALID_ANNOTATION_CONDITIONS else "day"
                    )
                self.save_frame_annotations(
                    fname,
                    boxes=fboxes,
                    condition=str(raw_cond),
                    is_hard_negative=(len(fboxes) == 0),
                    label_source="auto",
                    reviewed=False,
                )
                persisted_count += 1

        return {
            "model_scale": norm_scale,
            "half": False,
            "persisted": bool(persist),
            "persisted_count": persisted_count,
            "predictions": predictions,
        }

    def save_frame_annotations(
        self,
        image_name: str,
        *,
        boxes: Sequence[dict[str, Any]],
        condition: str = "day",
        is_hard_negative: bool = False,
        label_source: str = "human",
        reviewed: bool = True,
    ) -> dict[str, Any]:
        """Persist normalized YOLO `.txt` boxes with provenance (`label_source` & `reviewed`)."""
        img_path = self.resolve_image_file(image_name)
        norm_cond = _normalize_condition(condition)
        hard_neg = bool(is_hard_negative)
        norm_source = str(label_source or "human").strip().lower()
        if norm_source not in {"auto", "human", "imported"}:
            raise ConfigValidationError(
                f"Invalid label_source={label_source!r}; expected 'auto', 'human', or 'imported'."
            )

        yolo_lines: list[str] = []
        if not hard_neg:
            for idx, b in enumerate(boxes):
                cid = int(b["class_id"])
                if cid not in EXPECTED_CAMPUS_CLASSES:
                    raise ConfigValidationError(
                        f"Box #{idx + 1} has invalid class_id={cid}; expected 0..5."
                    )
                xc = float(b["xc"])
                yc = float(b["yc"])
                bw = float(b["w"])
                bh = float(b["h"])
                if bw <= 0.0 or bh <= 0.0 or bw > 1.0 or bh > 1.0:
                    raise ConfigValidationError(
                        f"Box #{idx + 1} width/height must be in (0, 1], got ({bw}, {bh})."
                    )
                # Clamp edges strictly inside [0, 1]
                x1 = max(0.0, min(1.0, xc - bw * 0.5))
                y1 = max(0.0, min(1.0, yc - bh * 0.5))
                x2 = max(0.0, min(1.0, xc + bw * 0.5))
                y2 = max(0.0, min(1.0, yc + bh * 0.5))
                c_bw = x2 - x1
                c_bh = y2 - y1
                if c_bw <= 1e-4 or c_bh <= 1e-4:
                    continue
                c_xc = (x1 + x2) * 0.5
                c_yc = (y1 + y2) * 0.5
                yolo_lines.append(f"{cid} {c_xc:.6f} {c_yc:.6f} {c_bw:.6f} {c_bh:.6f}")

        self._ensure_dirs()
        lbl_path = self.labels_dir / f"{img_path.stem}.txt"
        lbl_path.write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
            encoding="utf-8",
        )

        eff_hard_neg = bool(hard_neg or len(yolo_lines) == 0)
        parsed_saved_boxes = self._parse_yolo_boxes("\n".join(yolo_lines))

        meta = self.load_metadata()
        frames_meta = meta.setdefault("frames", {})
        prev = frames_meta.get(img_path.name) or {}
        frames_meta[img_path.name] = {
            **prev,
            "condition": norm_cond,
            "is_hard_negative": eff_hard_neg,
            "annotated": True,
            "label_source": norm_source,
            "reviewed": bool(reviewed),
            "box_count": len(yolo_lines),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._save_metadata(meta)

        return {
            "status": "saved",
            "image_name": img_path.name,
            "condition": norm_cond,
            "is_hard_negative": eff_hard_neg,
            "has_label_file": True,
            "label_source": norm_source,
            "reviewed": bool(reviewed),
            "box_count": len(yolo_lines),
            "boxes": parsed_saved_boxes,
        }

    def mark_frames_reviewed(
        self,
        image_names: Sequence[str],
        *,
        reviewed: bool = True,
        provenance: str = "human",
    ) -> dict[str, Any]:
        """Mark one or more labeled frames as human-reviewed (`[REQ-014-03]`)."""
        if not image_names:
            raise ConfigValidationError("Provide at least one frame image filename to review.")
        if provenance not in {"human", "bulk_accepted"}:
            raise ConfigValidationError("provenance must be 'human' or 'bulk_accepted'.")
        self._ensure_dirs()
        meta = self.load_metadata()
        frames_meta = meta.setdefault("frames", {})
        now_iso = datetime.now(timezone.utc).isoformat()
        updated: list[str] = []

        for raw_name in image_names:
            img_path = self.resolve_image_file(raw_name)
            lbl_path = self.labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                raise ConfigValidationError(
                    f"Cannot mark {img_path.name!r} reviewed before its .txt label file exists."
                )
            boxes = self._parse_yolo_boxes(lbl_path.read_text(encoding="utf-8"))
            prev = frames_meta.get(img_path.name) or {}
            prev_source = str(prev.get("label_source") or "human").strip().lower()
            frames_meta[img_path.name] = {
                **prev,
                "annotated": True,
                "is_hard_negative": bool(prev.get("is_hard_negative", len(boxes) == 0)),
                "box_count": len(boxes),
                "label_source": provenance,
                "reviewed_by_action": provenance,
                "reviewed": bool(reviewed),
                "reviewed_at_utc": now_iso if reviewed else None,
                "updated_at_utc": now_iso,
            }
            updated.append(img_path.name)

        self._save_metadata(meta)
        return {
            "status": "updated",
            "reviewed": bool(reviewed),
            "reviewed_count": len(updated),
            "images": updated,
        }

    def finalize_splits_and_profile(
        self,
        *,
        exclude_unlabeled: bool = True,
        seed: int = 42,
        segment_seconds: int = 60,
        boundary_trim_seconds: int = 5,
    ) -> dict[str, Any]:
        """Rebuild leakage-free `train/val/test` splits, `data.yaml`, and 6-point health report (`[REQ-015-06]`)."""
        self._ensure_dirs()
        discovered_rel: list[str] = []
        labeled_rel: list[str] = []
        unlabeled_names: list[str] = []

        label_files = (
            {e.name for e in os.scandir(self.labels_dir) if e.is_file()}
            if self.labels_dir.is_dir()
            else set()
        )
        for entry in sorted(os.scandir(self.images_dir), key=lambda e: e.name):
            if not entry.is_file() or Path(entry.name).suffix.lower() not in _IMAGE_EXTS:
                continue
            img_p = Path(os.path.abspath(entry.path))
            rel_posix = (
                img_p.relative_to(self.repo_root).as_posix()
                if img_p.is_relative_to(self.repo_root)
                else img_p.resolve().relative_to(self.repo_root).as_posix()
            )
            discovered_rel.append(rel_posix)
            if f"{Path(entry.name).stem}.txt" in label_files:
                labeled_rel.append(rel_posix)
            else:
                unlabeled_names.append(entry.name)

        if exclude_unlabeled:
            if discovered_rel and not labeled_rel:
                raise ConfigValidationError(
                    "No labeled frames found to build splits. Run Auto-Label (COCO), "
                    "Save frame annotations, or import YOLO .zip labels first."
                )
            rel_images = labeled_rel
            excluded_unlabeled = len(unlabeled_names)
        else:
            rel_images = discovered_rel
            excluded_unlabeled = 0

        metadata = self.load_metadata()
        frames_meta = metadata.setdefault("frames", {})
        split_plan = build_segment_split_plan(
            rel_images,
            frames_meta,
            seed=seed,
            segment_seconds=segment_seconds,
            boundary_trim_seconds=boundary_trim_seconds,
        )
        splits = split_plan["splits"]
        time_block_map: dict[str, str] = {}
        for image_name, frame_meta in frames_meta.items():
            group_key = str(frame_meta.get("split_group") or "")
            if group_key:
                time_block_map[image_name] = group_key
                time_block_map[Path(image_name).stem] = group_key
        validate_split_anti_leakage(
            splits,
            time_block_map=time_block_map,
            repo_root=self.repo_root,
            max_hamming=4,
        )
        metadata["split_parameters"] = split_plan["split_parameters"]
        metadata["realized_split_ratios"] = split_plan["realized_ratios"]
        metadata["coverage_gaps"] = split_plan["coverage_gaps"]
        metadata["clip_split_coverage"] = split_plan["clip_split_coverage"]
        metadata["clip_coverage_warnings"] = split_plan["clip_coverage_warnings"]
        self._save_metadata(metadata)
        for sp_name in ("train", "val", "test"):
            rows = splits[sp_name]
            self._split_file(sp_name).write_text(
                "\n".join(rows) + ("\n" if rows else ""),
                encoding="utf-8",
            )

        rel_ds = self.dataset_dir.relative_to(self.repo_root).as_posix()
        train_rel = (
            self.paths.split_rel_for_data_yaml("train")
            if self._uses_env_active_dataset
            else "splits/train.txt"
        )
        val_rel = (
            self.paths.split_rel_for_data_yaml("val")
            if self._uses_env_active_dataset
            else "splits/val.txt"
        )
        test_rel = (
            self.paths.split_rel_for_data_yaml("test")
            if self._uses_env_active_dataset
            else "splits/test.txt"
        )
        self.dataset_yaml_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset_yaml_path.write_text(
            f"path: {rel_ds}\n"
            f"train: {train_rel}\n"
            f"val: {val_rel}\n"
            f"test: {test_rel}\n"
            "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )

        report = profile_dataset(self.dataset_dir, repo_root=self.repo_root)
        meta_frames = self.load_metadata().get("frames", {})
        hard_neg_count = sum(
            1 for item in meta_frames.values() if bool(item.get("is_hard_negative"))
        )
        report["hard_negative_frames"] = hard_neg_count

        clip_group_count = len(split_plan["clip_segment_counts"])
        split_warning = None
        if split_plan["sparse_clips"]:
            split_warning = (
                f"{len(split_plan['sparse_clips'])} clip(s) have fewer than 10 sampled time segments; "
                "class and lighting coverage may be limited."
            )
        report["clip_group_count"] = clip_group_count
        report["clip_segment_counts"] = split_plan["clip_segment_counts"]
        report["clip_split_coverage"] = split_plan["clip_split_coverage"]
        report["clip_coverage_warnings"] = split_plan["clip_coverage_warnings"]
        report["sparse_clips"] = split_plan["sparse_clips"]
        report["excluded_unlabeled_count"] = excluded_unlabeled
        report["split_warning"] = split_warning
        report["split_parameters"] = split_plan["split_parameters"]
        report["realized_split_ratios"] = split_plan["realized_ratios"]
        report["split_ratio_deltas"] = split_plan["ratio_deltas"]
        report["boundary_buffer_count"] = split_plan["buffer_count"]
        report["coverage_gaps"] = split_plan["coverage_gaps"]
        report["timestamp_warning_count"] = sum(
            bool(item.get("timestamp_warning")) for item in meta_frames.values()
        )
        report["class_coverage_warnings"] = [
            f"{split_name} has no {class_name} instances"
            for split_name, classes in report.get("class_distribution", {}).get("by_split", {}).items()
            for class_name, count in classes.items()
            if split_name in {"val", "test"} and not count
        ]

        (self.dataset_dir / "profile_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        (self.dataset_dir / "profile_report.md").write_text(
            render_profile_markdown(report),
            encoding="utf-8",
        )

        return {
            "status": "finalized",
            "total_images": report["total_images"],
            "discovered_images": len(discovered_rel),
            "excluded_unlabeled_count": excluded_unlabeled,
            "unlabeled_images": unlabeled_names[:50],
            "clip_group_count": clip_group_count,
            "clip_segment_counts": split_plan["clip_segment_counts"],
            "clip_split_coverage": split_plan["clip_split_coverage"],
            "clip_coverage_warnings": split_plan["clip_coverage_warnings"],
            "split_warning": split_warning,
            "split_guidance": split_warning,
            "total_boxes": report["total_boxes"],
            "splits": report["splits"],
            "hard_negative_frames": hard_neg_count,
            "session_split_overlaps": len(
                report["near_duplicates"]["session_split_overlaps"]
            ),
            "annotation_issues": report["annotation_issues"]["total"],
            "realized_split_ratios": split_plan["realized_ratios"],
            "boundary_buffer_count": split_plan["buffer_count"],
            "coverage_gaps": split_plan["coverage_gaps"],
            "class_coverage_warnings": report["class_coverage_warnings"],
            "split_parameters": split_plan["split_parameters"],
        }

    def import_direct_yolo_zip(
        self,
        *,
        zip_stream: BinaryIO,
        max_upload_bytes: int = 512 * 1024 * 1024,
        mark_reviewed: bool = True,
        max_entries: int = 10_000,
    ) -> dict[str, Any]:
        """Stream and validate a standard YOLO `.txt`/`.zip` archive directly into `campus6/labels/` without CVAT."""
        self._ensure_dirs()
        expected_stems = {
            p.stem
            for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        }
        if not expected_stems:
            raise ConfigValidationError(
                "No extracted frames found in Campus6 images directory; sample frames first."
            )

        imports_dir = self.paths.annotations_dir / "imports"
        imports_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = imports_dir / f"._direct_{secrets.token_hex(6)}.zip"
        written = 0
        try:
            with tmp_zip.open("wb") as fh:
                while True:
                    chunk = zip_stream.read(256 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_upload_bytes:
                        raise ConfigValidationError(
                            f"Uploaded YOLO ZIP exceeds limit ({max_upload_bytes // (1024 * 1024)} MB)."
                        )
                    fh.write(chunk)
            if written == 0:
                raise ConfigValidationError("Uploaded YOLO ZIP archive is empty.")

            imp_res = import_cvat_yolo_zip(
                zip_path=tmp_zip,
                dest_labels_dir=self.labels_dir,
                expected_stems=expected_stems,
                max_entries=max_entries,
            )
        except zipfile.BadZipFile as exc:
            raise ConfigValidationError("Invalid or corrupted ZIP archive.") from exc
        finally:
            tmp_zip.unlink(missing_ok=True)

        meta = self.load_metadata()
        frames_meta = meta.setdefault("frames", {})
        now_iso = datetime.now(timezone.utc).isoformat()
        for entry in os.scandir(self.images_dir):
            if not entry.is_file() or Path(entry.name).suffix.lower() not in _IMAGE_EXTS:
                continue
            lbl_file = self.labels_dir / f"{Path(entry.name).stem}.txt"
            if lbl_file.is_file():
                boxes = self._parse_yolo_boxes(lbl_file.read_text(encoding="utf-8"))
                prev = frames_meta.get(entry.name) or {}
                frames_meta[entry.name] = {
                    **prev,
                    "annotated": True,
                    "is_hard_negative": len(boxes) == 0,
                    "label_source": "imported",
                    "reviewed": bool(mark_reviewed),
                    "box_count": len(boxes),
                    "updated_at_utc": now_iso,
                }
        self._save_metadata(meta)

        return {
            "status": "imported",
            "labeled_frames": int(imp_res["accepted_frames"]),
            "accepted_boxes": int(imp_res["accepted_boxes"]),
            "empty_negative_frames": int(imp_res["empty_negative_frames"]),
            "reviewed": bool(mark_reviewed),
            "quarantined": imp_res["quarantined"],
        }
