"""Data Vault indexing, anti-leakage dataset splits, and lock-free freeze service."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES
from video_analytics.common.logging import get_logger
from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.dashboard.services.routing_service import ModelRoutingService
from video_analytics.dataset.curation import (
    MENUS_REFERENCE,
    THREE_CAUTIONS,
    freeze_dataset_version,
)
from video_analytics.storage.models import DatasetSplit
from video_analytics.storage.repositories import AnalyticsRepository

logger = get_logger("dashboard.services.dataset")


class DatasetStudioService:
    """Typed service for Data Vault, dataset versions, SQL `GROUP BY` splits, and lock-free freezing."""

    def __init__(self, ctx: ServiceContext, routing: ModelRoutingService) -> None:
        self.ctx = ctx
        self.routing = routing

    def load_dataset_studio_context(self) -> dict[str, Any]:
        """Return cached 6-Point Dataset Health Profile + 8-Menu & Three Cautions metadata."""
        paths = self.ctx.paths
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
            splits_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
            for sp_name in ("train", "val", "test"):
                sp_file = paths.split_path(sp_name)
                if sp_file.is_file():
                    splits_counts[sp_name] = sum(
                        1
                        for ln in sp_file.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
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

        weather_summary: dict[str, int] = {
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
                is_syn = "_syn_night" in ln or "_syn_fog" in ln or "_syn_rain" in ln
                if sp_name == "train":
                    if "_syn_night" in ln:
                        weather_summary["train_syn_night"] += 1
                        weather_summary["train_syn_total"] += 1
                    elif "_syn_fog" in ln:
                        weather_summary["train_syn_fog"] += 1
                        weather_summary["train_syn_total"] += 1
                    elif "_syn_rain" in ln:
                        weather_summary["train_syn_rain"] += 1
                        weather_summary["train_syn_total"] += 1
                    else:
                        weather_summary["train_real"] += 1
                elif sp_name == "val":
                    weather_summary["val_total"] += 1
                    if is_syn:
                        weather_summary["val_test_synthetic"] += 1
                else:
                    weather_summary["test_total"] += 1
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
        """Validate anti-leakage, compute file hashes outside write lock, and bulk-replace `DatasetSplit`."""
        assignments = payload.get("assignments")
        if not isinstance(assignments, list) or not assignments:
            raise ValueError("'assignments' must be a non-empty list of session splits.")

        # Step 1: Read-only DB validation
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

        # Step 2: Disk scan & SHA-256 label hashing OUTSIDE open DB write lock
        paths = self.ctx.paths
        ds_dir = (self.ctx.repo_root / data_yaml_path).resolve().parent
        repo_resolved = self.ctx.repo_root.resolve()
        is_active_ds = ds_dir == paths.active_dataset_dir.resolve()
        img_dir = paths.dataset_images_dir if is_active_ds else (ds_dir / "images")
        lbl_dir = paths.dataset_labels_dir if is_active_ds else (ds_dir / "labels")
        splits_dir = paths.dataset_splits_dir if is_active_ds else (ds_dir / "splits")
        splits_dir.mkdir(parents=True, exist_ok=True)
        ds_rel_base = ds_dir.relative_to(repo_resolved).as_posix()
        lbl_rel_base = (
            paths.dataset_labels_rel if is_active_ds else f"{ds_rel_base}/labels"
        )
        img_rel_base = (
            paths.dataset_images_rel if is_active_ds else f"{ds_rel_base}/images"
        )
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
            pending_rows.append(
                (sp_n, sid_val, clip_id_val, task_id_val, cond_tag_val, rel_img)
            )

        sess_meta: dict[int, tuple[str, int | None, int | None, str | None]] = {}
        for item in assignments:
            sid = int(item["session_id"]) if item.get("session_id") is not None else None
            split_name = str(item.get("split") or item.get("split_type") or "").strip().lower()
            clip_id = int(item["clip_id"]) if item.get("clip_id") is not None else None
            task_id = (
                int(item["annotation_task_id"])
                if item.get("annotation_task_id") is not None
                else None
            )
            cond_tag = str(item["condition_tag"]).strip() if item.get("condition_tag") else None
            if sid is not None:
                if cond_tag is None:
                    cond_tag = sess_cond_lookup.get(sid)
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
            lbl_sha = (
                hashlib.sha256(lbl_abs.read_bytes()).hexdigest()
                if lbl_abs.is_file()
                else None
            )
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
            sp_file.write_text(
                "\n".join(entries) + ("\n" if entries else ""), encoding="utf-8"
            )

        # Step 3: Minimal bulk write transaction
        with self.ctx.db_scope() as session:
            AnalyticsRepository(session).replace_dataset_splits(
                int(dataset_id), staged_entities
            )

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

            time_block_map: dict[str, str] = {}
            sess_ids = repo.list_dataset_session_ids(int(dataset_id))
            if sess_ids:
                vs_map = {
                    int(vs.session_id): vs
                    for vs in repo.list_video_sessions_by_ids(sess_ids)
                }
                for clip in repo.list_clips_by_session_ids(sess_ids):
                    vs = vs_map.get(int(clip.session_id))
                    if vs and vs.time_block:
                        time_block_map[Path(clip.file_path).stem] = vs.time_block

        # CPU/Disk-intensive perceptual dHash & SHA-256 check runs with ZERO DB lock held
        manifest = freeze_dataset_version(
            ds_dir,
            repo_root=self.ctx.repo_root,
            max_hamming=max_hamming,
            time_block_map=time_block_map or None,
            require_thesis_grade=bool(opts.get("require_thesis_grade", False)),
            snapshot_on_freeze=bool(opts.get("snapshot_on_freeze", False)),
        )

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
                "quality_tier": manifest["quality_tier"],
                "thesis_eval_ready": manifest["thesis_eval_ready"],
                "provenance": manifest["provenance"],
                "snapshot_dir": manifest["snapshot_dir"],
                "total_images": manifest["total_images"],
                "splits": manifest["splits"],
                "frozen_at": frozen_ds.frozen_at.isoformat() if frozen_ds.frozen_at else None,
            }


DatasetVaultServiceMixin = DatasetStudioService
