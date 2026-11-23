"""Video sessions, Data Vault indexing, anti-leakage dataset splits, and freeze service mixin."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from video_analytics.capture.video_source import VALID_VIDEO_FILE_EXTS
from video_analytics.common.config import ConfigValidationError, EXPECTED_CAMPUS_CLASSES
from video_analytics.common.logging import get_logger
from video_analytics.dataset.curation import (
    MENUS_REFERENCE,
    THREE_CAUTIONS,
    freeze_dataset_version,
)
from video_analytics.dataset.vault import probe_video_clip
from video_analytics.storage.models import Dataset, DatasetSplit, VideoClip, VideoSession
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import session_scope

logger = get_logger("dashboard.services.dataset")


class DatasetVaultServiceMixin:
    """Service methods for Data Vault, video sessions/clips, splits, and dataset freezing."""

    def load_dataset_studio_context(self) -> dict[str, Any]:
        """Return cached 6-Point Dataset Health Profile + 8-Menu & Three Cautions metadata in < 5 ms."""
        ds_dir = self.repo_root / "data" / "datasets" / "campus6"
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
            splits_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
            for sp_name in ("train", "val", "test"):
                sp_file = ds_dir / "splits" / f"{sp_name}.txt"
                if sp_file.is_file():
                    splits_counts[sp_name] = sum(
                        1 for ln in sp_file.read_text(encoding="utf-8").splitlines() if ln.strip()
                    )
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
                        cname: {"small": 0, "medium": 0, "large": 0}
                        for cname in EXPECTED_CAMPUS_CLASSES.values()
                    },
                },
                "per_session_counts": [],
                "near_duplicates": {
                    "max_hamming": 4,
                    "session_split_overlaps": [],
                    "cross_split_pairs": [],
                },
                "annotation_issues": {
                    "total": 0,
                    "counts_by_type": {},
                    "items": [],
                },
            }

        version_registry: list[dict[str, str]] = []
        readme_path = self.repo_root / "data" / "README.md"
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
                    if stripped.startswith("|") and "Project Name" not in stripped and ":---" not in stripped:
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

        return {
            "dataset_path": "data/datasets/campus6",
            "has_cached_report": has_cached_report,
            "splits": profile.get("splits", {"train": 0, "val": 0, "test": 0}),
            "profile": profile,
            "menus_reference": list(MENUS_REFERENCE),
            "three_cautions": list(THREE_CAUTIONS),
            "version_registry": version_registry,
        }

    def list_vault_assets(
        self,
        category: str = "raw_videos",
        *,
        page: int = 1,
        per_page: int = 24,
        q: str = "",
    ) -> dict[str, Any]:
        """Return paginated project Data Vault items enriched with DB detector metadata."""
        db_models: list[dict[str, Any]] | None = None
        if category == "trained_models":
            db_models = self.get_model_routing_context().get("detector_models", [])
        return self.vault.list_assets(
            category,
            page=page,
            per_page=per_page,
            q=q,
            db_models=db_models,
        )

    def list_available_clips(self) -> list[str]:
        """Return repo-relative video clips under `data/raw/` (uploads newest first, then records)."""
        raw_dir = self.repo_root / "data" / "raw"
        if not raw_dir.is_dir():
            return []
        allowed = set(VALID_VIDEO_FILE_EXTS)
        uploads_dir = raw_dir / "uploads"
        records_dir = raw_dir / "video_records"

        up_clips: list[Path] = []
        if uploads_dir.is_dir():
            up_clips = sorted(
                (
                    p
                    for p in uploads_dir.rglob("*")
                    if p.is_file()
                    and not p.name.startswith("._tmp_")
                    and p.suffix.lower() in allowed
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )

        rec_clips: list[Path] = []
        if records_dir.is_dir():
            rec_clips = sorted(
                p
                for p in records_dir.rglob("*")
                if p.is_file()
                and not p.name.startswith(".")
                and p.suffix.lower() in allowed
            )

        other_clips = sorted(
            p
            for p in raw_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in allowed
            and p not in up_clips
            and p not in rec_clips
        )
        merged = (up_clips + rec_clips + other_clips)[:100]
        return [
            p.resolve().relative_to(self.repo_root.resolve()).as_posix()
            for p in merged
        ]

    def _resolve_repo_rel_path(self, rel_path: str) -> Path:
        raw = str(rel_path or "").strip().replace("\\", "/")
        if not raw or raw.startswith("/") or ":" in raw or ".." in Path(raw).parts:
            raise ConfigValidationError(f"Unsafe or non-relative path: {rel_path!r}")
        resolved = (self.repo_root / raw).resolve()
        try:
            resolved.relative_to(self.repo_root.resolve())
        except ValueError as exc:
            raise ConfigValidationError(f"Path escapes repository root: {rel_path!r}") from exc
        return resolved

    def list_video_sessions_and_clips(self) -> list[dict[str, Any]]:
        """List Domain 2 `VideoSession` rows with associated `VideoClip` metadata."""
        with session_scope(self.session_factory) as session:
            sessions = session.scalars(
                select(VideoSession)
                .where(VideoSession.not_deleted())
                .order_by(VideoSession.session_id.desc())
            ).all()
            clips_by_sess: dict[int, list[VideoClip]] = {}
            for clip in session.scalars(
                select(VideoClip).order_by(VideoClip.clip_id.asc())
            ).all():
                clips_by_sess.setdefault(int(clip.session_id), []).append(clip)

            return [
                {
                    "session_id": int(vs.session_id),
                    "session_code": vs.session_code,
                    "source_dir": vs.source_dir,
                    "time_block": vs.time_block,
                    "condition_tag": vs.condition_tag,
                    "fps": vs.fps,
                    "start_time": vs.start_time.isoformat() if vs.start_time else None,
                    "clips": [
                        {
                            "clip_id": int(c.clip_id),
                            "file_path": c.file_path,
                            "sha256": c.sha256,
                            "fps": c.fps,
                            "duration_s": c.duration_s,
                            "width": c.width,
                            "height": c.height,
                            "frame_count": c.frame_count,
                        }
                        for c in clips_by_sess.get(int(vs.session_id), [])
                    ],
                }
                for vs in sessions
            ]

    def register_video_session_and_clip(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register a `VideoSession` and optional OpenCV-probed `VideoClip`."""
        session_code = str(payload.get("session_code") or "").strip()
        source_dir = str(payload.get("source_dir") or "").strip().replace("\\", "/")
        clip_path = str(payload.get("clip_path") or "").strip().replace("\\", "/")
        if not session_code:
            raise ValueError("session_code is required.")
        if not source_dir and clip_path:
            source_dir = Path(clip_path).parent.as_posix()
        self._resolve_repo_rel_path(source_dir or "data/raw")

        clip_meta: dict[str, Any] | None = None
        if clip_path:
            abs_clip = self._resolve_repo_rel_path(clip_path)
            clip_meta = probe_video_clip(abs_clip)

        start_raw = payload.get("start_time")
        start_dt = (
            datetime.fromisoformat(str(start_raw))
            if start_raw
            else datetime.now(timezone.utc)
        )
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            cam = repo.get_active_camera(self.orchestrator.camera_id)
            vs = repo.register_video_session(
                session_code=session_code,
                source_dir=source_dir,
                start_time=start_dt,
                camera_id=int(cam.camera_id) if cam is not None else None,
                fps=clip_meta["fps"] if clip_meta else None,
                resolution_width=clip_meta["width"] if clip_meta else None,
                resolution_height=clip_meta["height"] if clip_meta else None,
                time_block=(
                    str(payload["time_block"]).strip()
                    if payload.get("time_block")
                    else None
                ),
                condition_tag=(
                    str(payload["condition_tag"]).strip()
                    if payload.get("condition_tag")
                    else None
                ),
                notes=str(payload.get("notes") or "") or None,
            )
            clip_id: int | None = None
            if clip_meta is not None:
                clip = repo.register_video_clip(
                    session_id=int(vs.session_id),
                    file_path=clip_path,
                    sha256=clip_meta["sha256"],
                    fps=clip_meta["fps"],
                    duration_s=clip_meta["duration_s"],
                    width=clip_meta["width"],
                    height=clip_meta["height"],
                    frame_count=clip_meta["frame_count"],
                )
                clip_id = int(clip.clip_id)

            return {
                "session_id": int(vs.session_id),
                "clip_id": clip_id,
                "session_code": vs.session_code,
                "time_block": vs.time_block,
                "clip_meta": clip_meta,
            }

    def list_datasets(self) -> list[dict[str, Any]]:
        """List all non-deleted Domain 2 `Dataset` versions with split counts."""
        with session_scope(self.session_factory) as session:
            rows = session.scalars(
                select(Dataset)
                .where(Dataset.not_deleted())
                .order_by(Dataset.dataset_id.desc())
            ).all()
            splits_map: dict[int, dict[str, int]] = {}
            for sp in session.scalars(select(DatasetSplit)).all():
                bucket = splits_map.setdefault(
                    int(sp.dataset_id), {"train": 0, "val": 0, "test": 0}
                )
                if sp.split_type in bucket:
                    bucket[sp.split_type] += 1

            return [
                {
                    "dataset_id": int(d.dataset_id),
                    "name": d.name,
                    "version": d.version,
                    "data_yaml_path": d.data_yaml_path,
                    "status": d.status,
                    "manifest_sha256": d.manifest_sha256,
                    "parent_dataset_id": d.parent_dataset_id,
                    "split_counts": splits_map.get(
                        int(d.dataset_id), {"train": 0, "val": 0, "test": 0}
                    ),
                    "frozen_at": d.frozen_at.isoformat() if d.frozen_at else None,
                    "created_at": d.created_at.isoformat() if d.created_at else None,
                }
                for d in rows
            ]

    def create_dataset_version(
        self, payload: dict[str, Any], *, created_by: int | None = None
    ) -> dict[str, Any]:
        """Create a mutable `draft` Dataset version record."""
        name = str(payload.get("name") or "campus6").strip()
        version = str(payload.get("version") or "").strip()
        data_yaml_path = str(
            payload.get("data_yaml_path") or "data/datasets/campus6/data.yaml"
        ).strip().replace("\\", "/")
        if not name or not version:
            raise ValueError("Dataset name and version are required.")
        self._resolve_repo_rel_path(data_yaml_path)

        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            ds = repo.create_dataset(
                name=name,
                version=version,
                data_yaml_path=data_yaml_path,
                created_by=created_by,
                parent_dataset_id=(
                    int(payload["parent_dataset_id"])
                    if payload.get("parent_dataset_id") is not None
                    else None
                ),
                split_seed=(
                    int(payload["split_seed"])
                    if payload.get("split_seed") is not None
                    else 42
                ),
                notes=str(payload.get("notes") or "") or None,
            )
            return {
                "dataset_id": int(ds.dataset_id),
                "name": ds.name,
                "version": ds.version,
                "status": ds.status,
                "data_yaml_path": ds.data_yaml_path,
            }

    def assign_dataset_splits(
        self, dataset_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Assign leakage-free session splits into DB and synchronize `splits/{train,val,test}.txt`."""
        assignments = payload.get("assignments")
        if not isinstance(assignments, list) or not assignments:
            raise ValueError("'assignments' must be a non-empty list of session splits.")

        with session_scope(self.session_factory) as session:
            ds = session.get(Dataset, int(dataset_id))
            if ds is None or ds.deleted_at is not None:
                raise ValueError(f"dataset_id={dataset_id} not found")
            if ds.status == "frozen":
                raise ValueError(f"dataset_id={dataset_id} is frozen and immutable")

            seen_sessions: dict[int, str] = {}
            seen_blocks: dict[str, str] = {}
            for item in assignments:
                raw_sid = item.get("session_id")
                sid = int(raw_sid) if raw_sid is not None else None
                split_name = str(item.get("split") or item.get("split_type") or "").strip().lower()
                if split_name not in {"train", "val", "test"}:
                    raise ValueError(f"Invalid split {split_name!r}")
                if sid is None:
                    if split_name != "train":
                        raise ValueError("session_id is required for val/test splits (web imagery restricted to train).")
                    continue
                vs = session.get(VideoSession, sid)
                if vs is None or vs.deleted_at is not None:
                    raise ValueError(f"session_id={sid} not found")
                if sid in seen_sessions and seen_sessions[sid] != split_name:
                    raise ValueError(
                        f"Session leakage blocked: session_id={sid} assigned to multiple splits"
                    )
                seen_sessions[sid] = split_name
                if vs.time_block:
                    if vs.time_block in seen_blocks and seen_blocks[vs.time_block] != split_name:
                        raise ValueError(
                            f"Time-block leakage blocked: {vs.time_block!r} assigned across splits"
                        )
                    seen_blocks[vs.time_block] = split_name

            for old_row in session.scalars(
                select(DatasetSplit).where(DatasetSplit.dataset_id == int(dataset_id))
            ).all():
                session.delete(old_row)
            session.flush()

            ds_dir = (self.repo_root / ds.data_yaml_path).resolve().parent
            repo_resolved = self.repo_root.resolve()
            img_dir = ds_dir / "images"
            lbl_dir = ds_dir / "labels"
            splits_dir = ds_dir / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            ds_rel_base = ds_dir.relative_to(repo_resolved).as_posix()
            all_disk_imgs = (
                sorted(
                    p.resolve().relative_to(repo_resolved).as_posix()
                    for p in img_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                )
                if img_dir.is_dir()
                else []
            )

            split_paths: dict[str, list[str]] = {"train": [], "val": [], "test": []}
            summary: dict[str, int] = {"train": 0, "val": 0, "test": 0}
            seen_img_paths: set[str] = set()
            pending_rows: list[tuple[str, int | None, int | None, int | None, str | None, str]] = []

            def _normalize_item_img(raw_img: str) -> str:
                rel_norm = str(raw_img).replace("\\", "/").lstrip("/")
                if not rel_norm.startswith("data/"):
                    return f"{ds_rel_base}/images/{Path(rel_norm).name}"
                return rel_norm

            def _queue_split_image(
                split_name: str,
                rel_img: str,
                sid: int | None,
                clip_id: int | None,
                task_id: int | None,
                cond_tag: str | None,
            ) -> None:
                if rel_img in seen_img_paths:
                    return
                seen_img_paths.add(rel_img)
                split_paths[split_name].append(rel_img)
                pending_rows.append((split_name, sid, clip_id, task_id, cond_tag, rel_img))

            sess_meta: dict[int, tuple[str, int | None, int | None, str | None]] = {}
            for item in assignments:
                sid = int(item["session_id"]) if item.get("session_id") is not None else None
                split_name = str(item.get("split") or item.get("split_type") or "").strip().lower()
                clip_id = int(item["clip_id"]) if item.get("clip_id") is not None else None
                task_id = int(item["annotation_task_id"]) if item.get("annotation_task_id") is not None else None
                cond_tag = str(item["condition_tag"]).strip() if item.get("condition_tag") else None
                if sid is not None:
                    if cond_tag is None:
                        vs_row = session.get(VideoSession, sid)
                        cond_tag = vs_row.condition_tag if vs_row else None
                    sess_meta[sid] = (split_name, clip_id, task_id, cond_tag)

                explicit_imgs = item.get("images")
                if isinstance(explicit_imgs, list) and explicit_imgs:
                    for p_rel in explicit_imgs:
                        _queue_split_image(
                            split_name,
                            _normalize_item_img(str(p_rel)),
                            sid,
                            clip_id,
                            task_id,
                            cond_tag,
                        )
                summary[split_name] += max(0, int(item.get("image_count", 0)))

            if not pending_rows and all_disk_imgs:
                if len(seen_sessions) == 1:
                    only_sid = next(iter(seen_sessions))
                    only_split, c_id, t_id, cond_t = sess_meta[only_sid]
                    for rel_img in all_disk_imgs:
                        _queue_split_image(only_split, rel_img, only_sid, c_id, t_id, cond_t)
                else:
                    clip_rows = {
                        int(c.session_id): Path(c.file_path).stem
                        for c in session.scalars(select(VideoClip)).all()
                    }
                    first_sid = next(iter(seen_sessions)) if seen_sessions else None
                    for rel_img in all_disk_imgs:
                        matched_sid = None
                        for sid in seen_sessions:
                            cstem = clip_rows.get(sid, "")
                            if cstem and cstem in Path(rel_img).stem:
                                matched_sid = sid
                                break
                        chosen_sid = matched_sid if matched_sid is not None else first_sid
                        if chosen_sid is not None and chosen_sid in sess_meta:
                            sp_n, c_id, t_id, cond_t = sess_meta[chosen_sid]
                        else:
                            sp_n = str(assignments[0].get("split") or "train").strip().lower()
                            c_id, t_id, cond_t = None, None, None
                        _queue_split_image(sp_n, rel_img, chosen_sid, c_id, t_id, cond_t)

            for sp_name, sid, clip_id, task_id, cond_tag, rel_img in pending_rows:
                stem = Path(rel_img).stem
                lbl_abs = lbl_dir / f"{stem}.txt"
                rel_lbl = f"{ds_rel_base}/labels/{stem}.txt"
                lbl_sha = hashlib.sha256(lbl_abs.read_bytes()).hexdigest() if lbl_abs.is_file() else None
                session.add(
                    DatasetSplit(
                        dataset_id=int(dataset_id),
                        session_id=sid,
                        clip_id=clip_id,
                        annotation_task_id=task_id,
                        split_type=sp_name,
                        image_path=rel_img,
                        label_path=rel_lbl,
                        condition_tag=cond_tag,
                        label_sha256=lbl_sha,
                    )
                )

            for sp_name, entries in split_paths.items():
                if entries:
                    summary[sp_name] = max(summary[sp_name], len(entries))
                (splits_dir / f"{sp_name}.txt").write_text(
                    "\n".join(entries) + ("\n" if entries else ""), encoding="utf-8"
                )
            session.flush()
            return {"dataset_id": int(dataset_id), "split_counts": summary}

    def freeze_dataset_record(
        self, dataset_id: int, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Run anti-leakage + `dHash <= 4` checks, write manifest SHA-256, and freeze Dataset."""
        opts = payload or {}
        max_hamming = int(opts.get("max_hamming", 4))
        with session_scope(self.session_factory) as session:
            ds = session.get(Dataset, int(dataset_id))
            if ds is None or ds.deleted_at is not None:
                raise ValueError(f"dataset_id={dataset_id} not found")
            ds_dir = (self.repo_root / ds.data_yaml_path).resolve().parent

            time_block_map: dict[str, str] = {}
            splits = session.scalars(
                select(DatasetSplit).where(DatasetSplit.dataset_id == int(dataset_id))
            ).all()
            if splits:
                sess_ids = {int(s.session_id) for s in splits}
                vs_map = {
                    int(vs.session_id): vs
                    for vs in session.scalars(
                        select(VideoSession).where(VideoSession.session_id.in_(sess_ids))
                    ).all()
                }
                for clip in session.scalars(
                    select(VideoClip).where(VideoClip.session_id.in_(sess_ids))
                ).all():
                    vs = vs_map.get(int(clip.session_id))
                    if vs and vs.time_block:
                        time_block_map[Path(clip.file_path).stem] = vs.time_block

            manifest = freeze_dataset_version(
                ds_dir,
                repo_root=self.repo_root,
                max_hamming=max_hamming,
                time_block_map=time_block_map or None,
            )
            repo = AnalyticsRepository(session)
            frozen_ds = repo.freeze_dataset(
                int(dataset_id),
                manifest_sha256=manifest["manifest_sha256"],
            )
            return {
                "dataset_id": int(frozen_ds.dataset_id),
                "status": frozen_ds.status,
                "manifest_sha256": frozen_ds.manifest_sha256,
                "total_images": manifest["total_images"],
                "splits": manifest["splits"],
                "frozen_at": frozen_ds.frozen_at.isoformat() if frozen_ds.frozen_at else None,
            }
