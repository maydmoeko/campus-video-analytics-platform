"""Data Vault indexing, anti-leakage dataset splits, and lock-free freeze service."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from video_analytics.common.config import ConfigValidationError
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.dashboard.services.dataset_explorer_service import (
    DatasetExplorerMixin,
)
from video_analytics.dashboard.services.dataset_readiness import (
    build_m1_readiness_summary,
)
from video_analytics.dashboard.services.routing_service import ModelRoutingService
from video_analytics.dataset.curation import (
    extract_session_group,
    freeze_dataset_version,
    verify_dataset_manifest,
)
from video_analytics.dataset.explorer import build_dataset_studio_context
from video_analytics.storage.models import DatasetSplit, VideoSession, utcnow
from video_analytics.storage.repositories import AnalyticsRepository


class DatasetStudioService(DatasetExplorerMixin):
    """Typed service for Data Vault, dataset versions, SQL `GROUP BY` splits, and lock-free freezing."""

    def __init__(self, ctx: ServiceContext, routing: ModelRoutingService) -> None:
        self.ctx = ctx
        self.routing = routing
        self._manifest_verify_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _manifest_cache_key(self, ds_dir: Path) -> tuple[Any, ...]:
        """Compute an mtime-based key invalidating cache immediately on any manifest/meta/split edit (`[REQ-017-12]`)."""
        resolved = ds_dir.resolve()
        watched = (
            resolved / "freeze_manifest.json",
            resolved / "annotations_meta.json",
            resolved / "splits" / "train.txt",
            resolved / "splits" / "val.txt",
            resolved / "splits" / "test.txt",
        )
        stamps: list[tuple[int, int]] = []
        for p in watched:
            try:
                st = p.stat()
                stamps.append((int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                stamps.append((0, 0))
        return (str(resolved), tuple(stamps))

    def _verify_manifest_cached(
        self, ds_dir: Path, *, expected_sha256: str | None = None
    ) -> dict[str, Any]:
        """Deduplicate `verify_dataset_manifest()` across studio context + dataset list while enforcing `expected_sha256`."""
        key = self._manifest_cache_key(ds_dir)
        cached = self._manifest_verify_cache.get(key)
        if cached is None:
            verified = verify_dataset_manifest(
                ds_dir,
                expected_sha256=expected_sha256,
                repo_root=self.ctx.repo_root,
            )
            if len(self._manifest_verify_cache) >= 32:
                self._manifest_verify_cache.clear()
            self._manifest_verify_cache[key] = dict(verified)
            return verified
        if expected_sha256 and cached.get("manifest_sha256") != expected_sha256:
            raise ValueError(
                f"Manifest SHA-256 mismatch: expected {expected_sha256}, found {cached.get('manifest_sha256')}."
            )
        return dict(cached)

    def load_dataset_studio_context(self) -> dict[str, Any]:
        """Return cached 6-Point Dataset Health Profile + 8-Menu, Three Cautions & M1 Readiness metadata."""
        context = build_dataset_studio_context(self.ctx.paths)
        freeze_info = context.get("freeze_info")
        if freeze_info:
            try:
                verified = self._verify_manifest_cached(self.ctx.paths.active_dataset_dir)
                freeze_info["verified"] = True
                freeze_info["metadata_sha256"] = verified["metadata_sha256"]
                freeze_info["thesis_eval_ready"] = verified["thesis_eval_ready"]
            except (OSError, ValueError, TypeError) as exc:
                freeze_info["verified"] = False
                freeze_info["thesis_eval_ready"] = False
                freeze_info["verification_error"] = str(exc)
        context["m1_readiness"] = build_m1_readiness_summary(self.ctx.paths, context)
        return context

    def list_vault_assets(
        self,
        category: str = "raw_videos",
        *,
        page: int = 1,
        per_page: int = 24,
        q: str = "",
        tier: str = "all",
    ) -> dict[str, Any]:
        """Return paginated project Data Vault items enriched with DB detector metadata."""
        db_models: list[dict[str, Any]] | None = None
        if category == "trained_models":
            db_models = self.routing.get_model_routing_context().get("detector_models", [])
        return self.ctx.vault.list_assets(
            category,
            page=page,
            per_page=per_page,
            q=q,
            tier=tier,
            db_models=db_models,
        )

    def list_datasets(self) -> list[dict[str, Any]]:
        """List all non-deleted Domain 2 `Dataset` versions with SQL `GROUP BY` split counts (`[REQ-010-07]`)."""
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            rows = repo.list_active_datasets()
            splits_map = repo.count_dataset_splits_by_dataset()

        results = []
        for d in rows:
            item = {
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
            if d.status == "frozen":
                try:
                    ds_dir = (self.ctx.repo_root / d.data_yaml_path).resolve().parent
                    verified = self._verify_manifest_cached(
                        ds_dir,
                        expected_sha256=d.manifest_sha256,
                    )
                    item["manifest_verified"] = True
                    item["thesis_eval_ready"] = verified["thesis_eval_ready"]
                    item["metadata_sha256"] = verified["metadata_sha256"]
                except (OSError, ValueError, TypeError) as exc:
                    item["manifest_verified"] = False
                    item["thesis_eval_ready"] = False
                    item["verification_error"] = str(exc)
            else:
                item["manifest_verified"] = False
                item["thesis_eval_ready"] = False
            results.append(item)
        return results

    def create_dataset_version(
        self, payload: dict[str, Any], *, created_by: int | None = None
    ) -> dict[str, Any]:
        """Create a mutable `draft` Dataset version record."""
        paths = self.ctx.paths
        default_name = paths.active_dataset_dir.name or "campus6"
        name = str(payload.get("name") or default_name).strip()
        version = str(payload.get("version") or "").strip()
        data_yaml_path = (
            str(payload.get("data_yaml_path") or paths.dataset_yaml_rel)
            .strip()
            .replace("\\", "/")
        )
        if not name or not version:
            raise ValueError("Dataset name and version are required.")
        self.ctx.resolve_repo_rel_path(data_yaml_path)

        with self.ctx.db_scope() as session:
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
            created = {
                "dataset_id": int(ds.dataset_id),
                "name": ds.name,
                "version": ds.version,
                "status": ds.status,
                "data_yaml_path": ds.data_yaml_path,
            }
        self.sync_splits_to_draft_datasets(
            dataset_id=created["dataset_id"], only_if_nonempty=True
        )
        return created

    def sync_splits_to_draft_datasets(
        self,
        *,
        dataset_id: int | None = None,
        only_if_nonempty: bool = False,
    ) -> dict[str, int]:
        """Synchronize `splits/{train,val,test}.txt` onto mutable `draft` Dataset rows (`[REQ-015-06]`)."""
        paths = self.ctx.paths
        active_ds_dir = paths.active_dataset_dir.resolve()
        lbl_dir = paths.dataset_labels_dir
        lbl_rel_base = paths.dataset_labels_rel
        img_rel_base = paths.dataset_images_rel

        meta_frames: dict[str, dict[str, Any]] = {}
        meta_path = active_ds_dir / "annotations_meta.json"
        if meta_path.is_file():
            try:
                raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw_meta, dict) and isinstance(raw_meta.get("frames"), dict):
                    meta_frames = raw_meta["frames"]
            except Exception:
                meta_frames = {}

        split_rows: list[tuple[str, str, str, str | None, str | None, str, str]] = []
        counts = {"train": 0, "val": 0, "test": 0}
        for sp_name in ("train", "val", "test"):
            sp_file = paths.split_path(sp_name)
            if not sp_file.is_file():
                continue
            seen_sp: set[str] = set()
            for raw_ln in sp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                clean_ln = raw_ln.strip().replace("\\", "/").lstrip("/")
                if not clean_ln:
                    continue
                img_name = Path(clean_ln).name
                rel_img = (
                    clean_ln
                    if clean_ln.startswith((f"{paths.data_rel}/", "data/"))
                    else f"{img_rel_base}/{img_name}"
                )
                if rel_img in seen_sp:
                    continue
                seen_sp.add(rel_img)
                counts[sp_name] += 1
                stem = Path(img_name).stem
                lbl_abs = lbl_dir / f"{stem}.txt"
                rel_lbl = f"{lbl_rel_base}/{stem}.txt"
                lbl_sha = (
                    hashlib.sha256(lbl_abs.read_bytes()).hexdigest()
                    if lbl_abs.is_file()
                    else None
                )
                fmeta = meta_frames.get(img_name) or {}
                cond_tag = str(
                    fmeta.get("lighting_bucket") or fmeta.get("condition") or ""
                ).strip() or None
                src_video = str(fmeta.get("source_video") or "").strip().replace("\\", "/").lstrip("/")
                sess_key = str(fmeta.get("split_group") or extract_session_group(stem) or "campus6_session")
                split_rows.append(
                    (sp_name, rel_img, rel_lbl, cond_tag, lbl_sha, sess_key, src_video)
                )

        if only_if_nonempty and not split_rows:
            return counts

        default_src_dir = paths.primary_raw_videos_rel.lstrip("/") or "data/raw/video_records"
        if default_src_dir.startswith("/") or ":" in default_src_dir:
            default_src_dir = "data/raw/video_records"

        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            candidates = (
                [repo.get_active_dataset(int(dataset_id))]
                if dataset_id is not None
                else list(repo.list_active_datasets())
            )
            matching_drafts = []
            for ds in candidates:
                if ds is None or ds.status != "draft":
                    continue
                try:
                    ds_dir = (self.ctx.repo_root / ds.data_yaml_path).resolve().parent
                except Exception:
                    continue
                if ds_dir == active_ds_dir:
                    matching_drafts.append(ds)

            if not matching_drafts:
                return counts

            active_sessions = list(repo.list_active_video_sessions())
            sess_by_code: dict[str, VideoSession] = {
                vs.session_code: vs for vs in active_sessions
            }
            clip_lookup: dict[str, tuple[int, int]] = {}
            if active_sessions:
                for cl in repo.list_clips_by_session_ids([int(v.session_id) for v in active_sessions]):
                    clip_lookup[str(cl.file_path).replace("\\", "/")] = (
                        int(cl.session_id),
                        int(cl.clip_id),
                    )

            default_cam = repo.get_first_active_camera()
            cam_id = int(default_cam.camera_id) if default_cam is not None else None
            resolved_ids: list[tuple[int, int | None]] = []

            for sp_n, _ri, _rl, cond_t, _sha, sess_key, src_vid in split_rows:
                if sess_key == "web" and sp_n == "train":
                    resolved_ids.append((None, None))
                    continue
                # Segment-based splits need distinct DB session keys even when
                # several segments came from the same source video. Preserve the
                # original clip relation only for non-segment grouped legacy rows.
                if src_vid and src_vid in clip_lookup and "#" not in sess_key:
                    resolved_ids.append(clip_lookup[src_vid])
                    continue
                vs_obj = sess_by_code.get(sess_key)
                if vs_obj is None:
                    src_dir = default_src_dir
                    if src_vid and "/" in src_vid and not src_vid.startswith("/") and ":" not in src_vid:
                        cand_dir = Path(src_vid).parent.as_posix()
                        if cand_dir and cand_dir != ".":
                            src_dir = cand_dir
                    vs_obj = VideoSession(
                        camera_id=cam_id,
                        session_code=sess_key,
                        source_dir=src_dir,
                        start_time=utcnow(),
                        time_block=sess_key if "#" in sess_key else None,
                        condition_tag=cond_t,
                    )
                    session.add(vs_obj)
                    session.flush()
                    sess_by_code[sess_key] = vs_obj
                resolved_ids.append((int(vs_obj.session_id), None))

            for ds in matching_drafts:
                entities = [
                    DatasetSplit(
                        dataset_id=int(ds.dataset_id),
                        session_id=sid,
                        clip_id=cid,
                        annotation_task_id=None,
                        split_type=sp_name,
                        image_path=rel_img,
                        label_path=rel_lbl,
                        condition_tag=cond_tag,
                        label_sha256=lbl_sha,
                    )
                    for (sp_name, rel_img, rel_lbl, cond_tag, lbl_sha, _sk, _sv), (sid, cid) in zip(
                        split_rows, resolved_ids
                    )
                ]
                repo.replace_dataset_splits(int(ds.dataset_id), entities)

        return counts

    def assign_dataset_splits(
        self, dataset_id: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate anti-leakage, compute file hashes outside write lock, and bulk-replace `DatasetSplit`."""
        assignments = payload.get("assignments")
        if not isinstance(assignments, list) or not assignments:
            raise ValueError("'assignments' must be a non-empty list of session splits.")

        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            ds = repo.get_active_dataset(int(dataset_id))
            if ds is None:
                raise ValueError(f"dataset_id={dataset_id} not found")
            if ds.status == "frozen":
                raise ValueError(f"dataset_id={dataset_id} is frozen and immutable")
            data_yaml_path = ds.data_yaml_path

            seen_sessions: dict[int, str] = {}
            seen_blocks: dict[str, str] = {}
            sess_cond_lookup: dict[int, str | None] = {}
            for item in assignments:
                raw_sid = item.get("session_id")
                sid = int(raw_sid) if raw_sid is not None else None
                split_name = str(item.get("split") or item.get("split_type") or "").strip().lower()
                if split_name not in {"train", "val", "test"}:
                    raise ValueError(f"Invalid split {split_name!r}")
                if sid is None:
                    if split_name != "train":
                        raise ValueError(
                            "session_id is required for val/test splits (web imagery restricted to train)."
                        )
                    continue
                vs = repo.get_active_video_session(sid)
                if vs is None:
                    raise ValueError(f"session_id={sid} not found")
                if sid in seen_sessions and seen_sessions[sid] != split_name:
                    raise ValueError(
                        f"Session leakage blocked: session_id={sid} assigned to multiple splits"
                    )
                seen_sessions[sid] = split_name
                sess_cond_lookup[sid] = vs.condition_tag
                if vs.time_block:
                    if vs.time_block in seen_blocks and seen_blocks[vs.time_block] != split_name:
                        raise ValueError(
                            f"Time-block leakage blocked: {vs.time_block!r} assigned across splits"
                        )
                    seen_blocks[vs.time_block] = split_name

            clip_rows = (
                {
                    int(c.session_id): Path(c.file_path).stem
                    for c in repo.list_clips_by_session_ids(seen_sessions.keys())
                }
                if seen_sessions
                else {}
            )

        paths = self.ctx.paths
        ds_dir = (self.ctx.repo_root / data_yaml_path).resolve().parent
        repo_resolved = self.ctx.repo_root.resolve()
        is_active_ds = ds_dir == paths.active_dataset_dir.resolve()
        img_dir = paths.dataset_images_dir if is_active_ds else (ds_dir / "images")
        lbl_dir = paths.dataset_labels_dir if is_active_ds else (ds_dir / "labels")
        splits_dir = paths.dataset_splits_dir if is_active_ds else (ds_dir / "splits")
        splits_dir.mkdir(parents=True, exist_ok=True)
        ds_rel_base = ds_dir.relative_to(repo_resolved).as_posix()
        lbl_rel_base = paths.dataset_labels_rel if is_active_ds else f"{ds_rel_base}/labels"
        img_rel_base = paths.dataset_images_rel if is_active_ds else f"{ds_rel_base}/images"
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
            if not rel_norm.startswith((f"{paths.data_rel}/", "data/")):
                return f"{img_rel_base}/{Path(rel_norm).name}"
            return rel_norm

        def _queue_split_image(
            sp_n: str,
            rel_img: str,
            sid_val: int | None,
            clip_id_val: int | None,
            task_id_val: int | None,
            cond_tag_val: str | None,
        ) -> None:
            if rel_img in seen_img_paths:
                return
            seen_img_paths.add(rel_img)
            split_paths[sp_n].append(rel_img)
            pending_rows.append((sp_n, sid_val, clip_id_val, task_id_val, cond_tag_val, rel_img))

        sess_meta: dict[int, tuple[str, int | None, int | None, str | None]] = {}
        for item in assignments:
            sid = int(item["session_id"]) if item.get("session_id") is not None else None
            split_name = str(item.get("split") or item.get("split_type") or "").strip().lower()
            clip_id = int(item["clip_id"]) if item.get("clip_id") is not None else None
            task_id = int(item["annotation_task_id"]) if item.get("annotation_task_id") is not None else None
            cond_tag = str(item["condition_tag"]).strip() if item.get("condition_tag") else None
            if sid is not None:
                if cond_tag is None:
                    cond_tag = sess_cond_lookup.get(sid)
                sess_meta[sid] = (split_name, clip_id, task_id, cond_tag)

            explicit_imgs = item.get("images")
            if isinstance(explicit_imgs, list) and explicit_imgs:
                for p_rel in explicit_imgs:
                    _queue_split_image(
                        split_name, _normalize_item_img(str(p_rel)), sid, clip_id, task_id, cond_tag
                    )
            summary[split_name] += max(0, int(item.get("image_count", 0)))

        if not pending_rows and all_disk_imgs:
            if len(seen_sessions) == 1:
                only_sid = next(iter(seen_sessions))
                only_split, c_id, t_id, cond_t = sess_meta[only_sid]
                for rel_img in all_disk_imgs:
                    _queue_split_image(only_split, rel_img, only_sid, c_id, t_id, cond_t)
            else:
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

        staged_entities: list[DatasetSplit] = []
        for sp_name, sid, clip_id, task_id, cond_tag, rel_img in pending_rows:
            stem = Path(rel_img).stem
            lbl_abs = lbl_dir / f"{stem}.txt"
            rel_lbl = f"{lbl_rel_base}/{stem}.txt"
            lbl_sha = hashlib.sha256(lbl_abs.read_bytes()).hexdigest() if lbl_abs.is_file() else None
            staged_entities.append(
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
            sp_file = paths.split_path(sp_name) if is_active_ds else (splits_dir / f"{sp_name}.txt")
            sp_file.parent.mkdir(parents=True, exist_ok=True)
            sp_file.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")

        with self.ctx.db_scope() as session:
            AnalyticsRepository(session).replace_dataset_splits(int(dataset_id), staged_entities)

        return {"dataset_id": int(dataset_id), "split_counts": summary}

    def freeze_dataset_record(
        self, dataset_id: int, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Run `dHash <= 4` + manifest SHA-256 OUTSIDE DB write lock, then commit frozen Dataset."""
        opts = payload or {}
        max_hamming = int(opts.get("max_hamming", 4))

        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            ds = repo.get_active_dataset(int(dataset_id))
            if ds is None:
                raise ValueError(f"dataset_id={dataset_id} not found")
            ds_dir = (self.ctx.repo_root / ds.data_yaml_path).resolve().parent

        manifest = freeze_dataset_version(
            ds_dir,
            repo_root=self.ctx.repo_root,
            max_hamming=max_hamming,
            require_thesis_grade=bool(opts.get("require_thesis_grade", False)),
            snapshot_on_freeze=bool(opts.get("snapshot_on_freeze", False)),
        )
        self._manifest_verify_cache.clear()

        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            frozen_ds = repo.freeze_dataset(
                int(dataset_id),
                manifest_sha256=manifest["manifest_sha256"],
            )
            return {
                "dataset_id": int(frozen_ds.dataset_id),
                "status": frozen_ds.status,
                "manifest_sha256": frozen_ds.manifest_sha256,
                "manifest_hash_version": manifest["manifest_hash_version"],
                "metadata_sha256": manifest["metadata_sha256"],
                "manifest_verified": True,
                "quality_tier": manifest["quality_tier"],
                "thesis_eval_ready": manifest["thesis_eval_ready"],
                "provenance": manifest["provenance"],
                "snapshot_dir": manifest["snapshot_dir"],
                "total_images": manifest["total_images"],
                "splits": manifest["splits"],
                "frozen_at": frozen_ds.frozen_at.isoformat() if frozen_ds.frozen_at else None,
            }


DatasetVaultServiceMixin = DatasetStudioService
