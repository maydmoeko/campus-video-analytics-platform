"""Recording video session, clip inventory, and bulk raw-clip scan service mixin."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from video_analytics.dataset.vault import probe_video_clip
from video_analytics.storage.models import VideoClip, VideoSession
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import session_scope


class VideoSessionServiceMixin:
    """Service methods for raw clip indexing, bulk folder-grouped import, and Domain 2 sessions."""

    def list_available_clips(self) -> list[str]:
        """Return repo-relative video clips under `data/raw/` using cached vault index (O(1) warm hit)."""
        fs_idx = self.vault._get_fs_index()
        raw_items = fs_idx.get("raw_videos", [])
        return [str(it["repo_path"]) for it in raw_items[:100] if it.get("repo_path")]

    def list_unregistered_raw_clips(self) -> list[dict[str, Any]]:
        """Return `data/raw/` video clips not yet registered in Domain 2 `video_clips`."""
        fs_idx = self.vault._get_fs_index()
        raw_items = fs_idx.get("raw_videos", [])
        if not raw_items:
            return []
        with session_scope(self.session_factory) as session:
            existing_paths = {
                str(p).replace("\\", "/")
                for p in session.scalars(select(VideoClip.file_path)).all()
            }
        return [
            {
                "repo_path": str(it["repo_path"]),
                "name": str(it["name"]),
                "folder": str(it.get("folder") or ""),
                "source_group": str(it.get("source_group") or "cctv_record"),
                "size_bytes": int(it.get("size_bytes") or 0),
                "suggested_session_code": self._infer_session_code(str(it["repo_path"])),
                "suggested_time_block": self._infer_time_block(str(it["repo_path"])),
            }
            for it in raw_items
            if str(it["repo_path"]).replace("\\", "/") not in existing_paths
        ]

    @staticmethod
    def _infer_session_code(rel_path: str) -> str:
        p = Path(rel_path)
        parent = p.parent.name
        if parent and parent.lower() not in {"raw", "uploads", "video_records"}:
            return parent
        return p.stem[:48] or "raw_session"

    @staticmethod
    def _infer_time_block(rel_path: str) -> str | None:
        low = rel_path.lower()
        if "_am" in low or "morning" in low:
            return "morning"
        if "_pm" in low or "afternoon" in low:
            return "afternoon"
        if "noon" in low or "midday" in low:
            return "noon"
        if "evening" in low or "dusk" in low:
            return "evening"
        if "night" in low:
            return "night"
        return None

    @staticmethod
    def _infer_condition_tag(rel_path: str) -> str:
        low = rel_path.lower()
        for cond in ("night", "rain", "fog", "crowded", "dusk", "low_light", "glare"):
            if cond in low:
                return cond
        return "day"

    def scan_and_register_raw_clips(
        self, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Idempotently bulk-scan `data/raw/` and group unregistered clips by folder into `VideoSession` + `VideoClip`."""
        opts = payload or {}
        default_cond = str(opts.get("condition_tag") or "").strip() or None
        self.vault.invalidate_cache()
        raw_items = self.vault._get_fs_index().get("raw_videos", [])

        with session_scope(self.session_factory) as session:
            existing_paths = {
                str(p).replace("\\", "/")
                for p in session.scalars(select(VideoClip.file_path)).all()
            }

        pending = [
            it
            for it in raw_items
            if str(it.get("repo_path") or "").replace("\\", "/") not in existing_paths
        ]
        skipped = len(raw_items) - len(pending)
        if not pending:
            return {
                "registered_clips": 0,
                "skipped_clips": skipped,
                "sessions_touched": 0,
                "errors": [],
            }

        # Probe OpenCV metadata outside DB write transaction to keep lock hold minimal
        probed: list[tuple[dict[str, Any], dict[str, Any]]] = []
        errors: list[str] = []
        for it in pending:
            rel = str(it["repo_path"]).replace("\\", "/")
            try:
                abs_clip = self._resolve_repo_rel_path(rel)
                meta = probe_video_clip(abs_clip)
                probed.append((it, meta))
            except Exception as exc:
                errors.append(f"{rel}: {exc}")

        registered = 0
        touched_session_ids: set[int] = set()
        with session_scope(self.session_factory) as session:
            repo = AnalyticsRepository(session)
            cam = repo.get_active_camera(self.orchestrator.camera_id)
            cam_id = int(cam.camera_id) if cam is not None else None
            sessions_by_code: dict[str, VideoSession] = {
                vs.session_code: vs
                for vs in session.scalars(
                    select(VideoSession).where(VideoSession.not_deleted())
                ).all()
            }

            for it, meta in probed:
                rel = str(it["repo_path"]).replace("\\", "/")
                sess_code = self._infer_session_code(rel)
                vs = sessions_by_code.get(sess_code)
                if vs is None:
                    vs = repo.register_video_session(
                        session_code=sess_code,
                        source_dir=Path(rel).parent.as_posix(),
                        start_time=datetime.now(timezone.utc),
                        camera_id=cam_id,
                        fps=meta["fps"],
                        resolution_width=meta["width"],
                        resolution_height=meta["height"],
                        time_block=self._infer_time_block(rel),
                        condition_tag=default_cond or self._infer_condition_tag(rel),
                    )
                    sessions_by_code[sess_code] = vs
                repo.register_video_clip(
                    session_id=int(vs.session_id),
                    file_path=rel,
                    sha256=meta["sha256"],
                    fps=meta["fps"],
                    duration_s=meta["duration_s"],
                    width=meta["width"],
                    height=meta["height"],
                    frame_count=meta["frame_count"],
                )
                registered += 1
                touched_session_ids.add(int(vs.session_id))

        return {
            "registered_clips": registered,
            "skipped_clips": skipped,
            "sessions_touched": len(touched_session_ids),
            "errors": errors,
        }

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
