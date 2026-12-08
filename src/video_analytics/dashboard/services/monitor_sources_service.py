"""Live Monitor camera and recorded clip source catalog (`[REQ-015-02]`)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit, urlunsplit

from video_analytics.capture.video_source import _expand_stream_env_vars
from video_analytics.common.config import ConfigValidationError
from video_analytics.common.paths import read_dotenv_values
from video_analytics.dataset.vault import format_vault_display_label, probe_video_header
from video_analytics.storage.repositories import AnalyticsRepository

if TYPE_CHECKING:
    from video_analytics.dashboard.services.context import ServiceContext


def redact_stream_uri(raw_uri: str) -> str:
    """Strip any user:password@ userinfo from stream URIs before returning to clients."""
    clean = str(raw_uri or "").strip()
    if "://" not in clean:
        return clean
    parts = urlsplit(clean)
    if "@" not in parts.netloc:
        return clean
    host_part = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, host_part, parts.path, parts.query, parts.fragment))


class MonitorSourcesMixin:
    """Mixin enumerating RTSP/file cameras, raw clips, previews, and camera registration."""

    ctx: ServiceContext

    def build_standby_jpeg(self, camera_name: str, status: str) -> bytes:  # pragma: no cover
        raise NotImplementedError

    def _load_line_store(self) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:  # pragma: no cover
        raise NotImplementedError

    def _save_line_store(
        self,
        clips_map: dict[str, dict[str, Any]],
        cam_clips: dict[str, str] | None = None,
    ) -> None:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _normalize_clip_key(source_uri: str | None, repo_root: Path) -> str:  # pragma: no cover
        raise NotImplementedError

    def list_monitor_sources(self) -> list[dict[str, Any]]:
        """List all configured RTSP/file cameras (masked `.env` `CAMERA_RTSP_URL`) and recorded clips (`[REQ-015-02]`)."""
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            cameras = repo.list_active_cameras(status=None)
            cam_lines_map: dict[int, dict[str, Any]] = {}
            for cam in cameras:
                cid = int(cam.camera_id)
                lns = repo.list_active_counting_lines(cid)
                if lns:
                    ln0 = lns[0]
                    cam_lines_map[cid] = {
                        "line_id": int(ln0.line_id),
                        "name": ln0.name,
                        "frame_width": int(ln0.frame_width),
                        "frame_height": int(ln0.frame_height),
                        "coordinates": [
                            {"x": int(ln0.coordinates[0]["x"]), "y": int(ln0.coordinates[0]["y"])},
                            {"x": int(ln0.coordinates[1]["x"]), "y": int(ln0.coordinates[1]["y"])},
                        ],
                        "in_direction": str(ln0.in_direction),
                    }
            clips_db = {
                str(c.file_path).replace("\\", "/"): {
                    "fps": c.fps,
                    "width": c.width,
                    "height": c.height,
                    "duration_s": c.duration_s,
                }
                for vs in repo.list_active_video_sessions()
                for c in repo.list_clips_by_session_ids([int(vs.session_id)])
            }

        with self.ctx.state_lock:
            clip_overrides, camera_clips = self._load_line_store()

        default_cam_id = int(self.ctx.orchestrator.camera_id)
        default_line = cam_lines_map.get(default_cam_id) or {
            "line_id": 1,
            "name": "main_gate_line",
            "frame_width": 1280,
            "frame_height": 720,
            "coordinates": [{"x": 150, "y": 420}, {"x": 1130, "y": 420}],
            "in_direction": "negative",
        }

        sources: list[dict[str, Any]] = []
        seen_rtsp_uris: set[str] = set()

        for cam in cameras:
            cid = int(cam.camera_id)
            cam_line = cam_lines_map.get(cid, default_line)
            if cam.source_type == "rtsp" and cam.rtsp_url:
                redacted = redact_stream_uri(cam.rtsp_url)
                seen_rtsp_uris.add(redacted.lower())
                sources.append(
                    {
                        "source_id": f"cam:{cid}",
                        "kind": "rtsp",
                        "camera_id": cid,
                        "camera_name": cam.name,
                        "label": cam.name,
                        "subtitle": cam.location or "RTSP Live Stream",
                        "source_uri": redacted,
                        "preview_url": f"/api/monitor/source-preview?source={quote(f'cam:{cid}', safe='')}",
                        "frame_width": int(cam.resolution_width or 1280),
                        "frame_height": int(cam.resolution_height or 720),
                        "has_clip_override": False,
                        "counting_line": cam_line,
                    }
                )
            elif cam.source_type == "file" and camera_clips.get(str(cid)):
                bound_clip = camera_clips[str(cid)]
                ovr = clip_overrides.get(bound_clip)
                fw = int(ovr["frame_width"]) if ovr else int(cam.resolution_width or cam_line["frame_width"])
                fh = int(ovr["frame_height"]) if ovr else int(cam.resolution_height or cam_line["frame_height"])
                sources.append(
                    {
                        "source_id": f"cam:{cid}",
                        "kind": "clip",
                        "camera_id": cid,
                        "camera_name": cam.name,
                        "label": cam.name,
                        "subtitle": cam.location or Path(bound_clip).name,
                        "source_uri": bound_clip,
                        "preview_url": f"/api/monitor/source-preview?source={quote(bound_clip, safe='/')}",
                        "frame_width": fw,
                        "frame_height": fh,
                        "has_clip_override": ovr is not None,
                        "counting_line": (
                            {**cam_line, **ovr, "line_id": int(cam_line["line_id"])}
                            if ovr
                            else cam_line
                        ),
                    }
                )

        dotenv_vals = read_dotenv_values(self.ctx.paths.env_file)
        raw_env_rtsp = str(dotenv_vals.get("CAMERA_RTSP_URL") or "").strip()
        if raw_env_rtsp:
            safe_env_lookup = {
                k: str(v or "")
                for k, v in dotenv_vals.items()
                if "PASS" not in k.upper()
                and "USER" not in k.upper()
                and "SECRET" not in k.upper()
            }
            expanded_rtsp = redact_stream_uri(
                _expand_stream_env_vars(raw_env_rtsp, extra_env=safe_env_lookup)
            )
            if (
                expanded_rtsp.lower().startswith("rtsp://")
                and "change_me" not in expanded_rtsp.lower()
                and expanded_rtsp.lower() not in seen_rtsp_uris
            ):
                seen_rtsp_uris.add(expanded_rtsp.lower())
                sources.append(
                    {
                        "source_id": "env:camera_rtsp",
                        "kind": "rtsp",
                        "camera_id": default_cam_id,
                        "camera_name": self.ctx.orchestrator.camera_name,
                        "label": f"{self.ctx.orchestrator.camera_name} (RTSP)",
                        "subtitle": urlsplit(expanded_rtsp).hostname or "Campus RTSP",
                        "source_uri": expanded_rtsp,
                        "preview_url": f"/api/monitor/source-preview?source={quote(f'cam:{default_cam_id}', safe='')}",
                        "frame_width": int(default_line["frame_width"]),
                        "frame_height": int(default_line["frame_height"]),
                        "has_clip_override": False,
                        "counting_line": default_line,
                    }
                )

        raw_items = self.ctx.vault._get_fs_index().get("raw_videos", [])
        for it in raw_items:
            rel = str(it.get("repo_path") or "").replace("\\", "/")
            if not rel:
                continue
            p = Path(rel)
            c_meta = dict(clips_db.get(rel) or {})
            if not c_meta.get("width") or not c_meta.get("height"):
                try:
                    c_meta.update(probe_video_header(self.ctx.resolve_repo_rel_path(rel)))
                except Exception:
                    pass
            ovr = clip_overrides.get(rel)
            fw = int(ovr["frame_width"]) if ovr else int(c_meta.get("width") or default_line["frame_width"])
            fh = int(ovr["frame_height"]) if ovr else int(c_meta.get("height") or default_line["frame_height"])
            eff_line = (
                {
                    "line_id": int(default_line["line_id"]),
                    "name": str(ovr.get("name") or default_line["name"]),
                    "frame_width": fw,
                    "frame_height": fh,
                    "coordinates": list(ovr["coordinates"]),
                    "in_direction": str(ovr["in_direction"]),
                }
                if ovr
                else default_line
            )
            sources.append(
                {
                    "source_id": f"clip:{rel}",
                    "kind": "clip",
                    "camera_id": default_cam_id,
                    "camera_name": self.ctx.orchestrator.camera_name,
                    "label": format_vault_display_label(p.name, "video"),
                    "subtitle": p.parent.name or "Recorded Clip",
                    "source_uri": rel,
                    "preview_url": f"/api/monitor/source-preview?source={quote(rel, safe='/')}",
                    "frame_width": fw,
                    "frame_height": fh,
                    "fps": c_meta.get("fps"),
                    "duration_s": c_meta.get("duration_s"),
                    "has_clip_override": ovr is not None,
                    "counting_line": eff_line,
                }
            )
        return sources

    def register_monitor_camera(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register an `rtsp` or `file` camera without exposing credentials (`[REQ-015-02]`)."""
        name = str(payload.get("name") or "").strip()
        location = str(payload.get("location") or "").strip() or None
        source_type = str(payload.get("source_type") or "rtsp").strip().lower()
        rtsp_url = str(payload.get("rtsp_url") or "").strip() or None
        clip_path = str(payload.get("clip_path") or "").strip().replace("\\", "/") or None

        if source_type not in {"rtsp", "file"}:
            raise ConfigValidationError("source_type must be 'rtsp' or 'file'.")
        width = int(payload.get("resolution_width") or 1280)
        height = int(payload.get("resolution_height") or 720)

        norm_clip: str | None = None
        if source_type == "rtsp":
            if not rtsp_url or not rtsp_url.lower().startswith("rtsp://"):
                raise ConfigValidationError("Provide a valid rtsp:// URL for an RTSP camera.")
            parts = urlsplit(rtsp_url)
            if "@" in parts.netloc:
                raise ConfigValidationError(
                    "Do not embed username/password in rtsp_url; configure CAMERA_RTSP_USER and CAMERA_RTSP_PASSWORD in .env."
                )
            if not parts.hostname:
                raise ConfigValidationError("rtsp_url must include a valid camera host or IP.")
        else:
            if not clip_path:
                raise ConfigValidationError("Provide a repository-relative clip_path for a Recorded Clip camera.")
            abs_clip = self.ctx.resolve_repo_rel_path(clip_path)
            if not abs_clip.is_file():
                raise FileNotFoundError(f"Recorded clip not found: {clip_path}")
            meta = probe_video_header(abs_clip)
            width, height = int(meta["width"]), int(meta["height"])
            norm_clip = self._normalize_clip_key(clip_path, self.ctx.repo_root)

        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            try:
                cam, line = repo.register_camera_with_default_line(
                    name=name,
                    source_type=source_type,
                    location=location,
                    rtsp_url=rtsp_url,
                    resolution_width=width,
                    resolution_height=height,
                )
            except ValueError as exc:
                raise ConfigValidationError(str(exc)) from exc
            created_cam_id = int(cam.camera_id)
            res = {
                "status": "created",
                "camera": {
                    "camera_id": created_cam_id,
                    "name": cam.name,
                    "location": cam.location,
                    "source_type": cam.source_type,
                    "rtsp_url": redact_stream_uri(cam.rtsp_url or "") if cam.rtsp_url else None,
                    "clip_path": norm_clip,
                    "resolution_width": cam.resolution_width,
                    "resolution_height": cam.resolution_height,
                },
                "line": {
                    "line_id": int(line.line_id),
                    "name": line.name,
                    "frame_width": int(line.frame_width),
                    "frame_height": int(line.frame_height),
                    "coordinates": line.coordinates,
                    "in_direction": line.in_direction,
                },
            }
        if norm_clip:
            with self.ctx.state_lock:
                clips_map, cam_clips = self._load_line_store()
                cam_clips[str(created_cam_id)] = norm_clip
                self._save_line_store(clips_map, cam_clips)
        return res

    def get_source_preview_jpeg(self, raw_source: str) -> bytes:
        """Return a fast disk-cached preview JPEG for a clip or standby JPEG for an RTSP camera."""
        src = str(raw_source or "").strip()
        if src.startswith("cam:") and src[4:].isdigit():
            with self.ctx.state_lock:
                _clips_map, cam_clips = self._load_line_store()
            bound_clip = cam_clips.get(src[4:])
            if bound_clip:
                return self.ctx.vault.get_or_create_thumbnail(bound_clip, max_width=640).read_bytes()
        if not src or src.startswith("cam:") or src.lower().startswith("rtsp://"):
            cam_label = self.ctx.orchestrator.camera_name
            if src.startswith("cam:") and src[4:].isdigit():
                with self.ctx.db_scope() as session:
                    cam = AnalyticsRepository(session).get_active_camera(int(src[4:]))
                    if cam is not None:
                        cam_label = cam.name
            return self.build_standby_jpeg(cam_label, "ready")
        thumb_path = self.ctx.vault.get_or_create_thumbnail(src, max_width=640)
        return thumb_path.read_bytes()
