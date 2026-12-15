"""Counting-line overrides and Live Monitor camera/clip source catalog (`[REQ-015-02]`, `[REQ-015-09]`)."""

from __future__ import annotations

import json
from pathlib import Path
import secrets
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from video_analytics.common.config import ConfigValidationError, CountingLineSpec
from video_analytics.dashboard.services.monitor_sources_service import (
    MonitorSourcesMixin,
    redact_stream_uri,
)
from video_analytics.dataset.vault import probe_video_header
from video_analytics.pipeline.orchestrator import (
    counting_line_row_to_spec,
    normalize_source_uri,
)
from video_analytics.storage.repositories import AnalyticsRepository

if TYPE_CHECKING:
    from video_analytics.dashboard.services.context import ServiceContext


class PipelineLinesAndSourcesMixin(MonitorSourcesMixin):
    """Mixin managing per-camera/per-clip counting lines and Live Monitor camera/clip sources."""

    ctx: ServiceContext

    @property
    def _clip_line_overrides_file(self) -> Path:
        return self.ctx.paths.runtime_dir / "counting_line_overrides.json"

    def _load_line_store(self) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        fp = self._clip_line_overrides_file
        if not fp.is_file():
            return {}, {}
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                clips = dict(raw["clips"]) if isinstance(raw.get("clips"), dict) else {}
                cam_clips = (
                    {str(k): str(v) for k, v in raw["camera_clips"].items() if v}
                    if isinstance(raw.get("camera_clips"), dict)
                    else {}
                )
                return clips, cam_clips
        except Exception:
            pass
        return {}, {}

    def _load_clip_line_overrides(self) -> dict[str, dict[str, Any]]:
        return self._load_line_store()[0]

    def _save_line_store(
        self,
        clips_map: dict[str, dict[str, Any]],
        cam_clips: dict[str, str] | None = None,
    ) -> None:
        fp = self._clip_line_overrides_file
        fp.parent.mkdir(parents=True, exist_ok=True)
        eff_cam_clips = (
            self._load_line_store()[1] if cam_clips is None else dict(cam_clips)
        )
        tmp = fp.parent / f"._tmp_lines_{secrets.token_hex(4)}.json"
        try:
            tmp.write_text(
                json.dumps(
                    {"clips": clips_map, "camera_clips": eff_cam_clips},
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            tmp.replace(fp)
        finally:
            tmp.unlink(missing_ok=True)

    def _save_clip_line_overrides(self, clips_map: dict[str, dict[str, Any]]) -> None:
        self._save_line_store(clips_map)

    @staticmethod
    def _validate_two_points(line_coords: Any) -> list[dict[str, int]]:
        if not isinstance(line_coords, list) or len(line_coords) != 2:
            raise ConfigValidationError("line_coordinates must contain exactly 2 points.")
        pts: list[dict[str, int]] = []
        for pt in line_coords:
            if isinstance(pt, dict):
                x_val, y_val = int(round(float(pt["x"]))), int(round(float(pt["y"])))
            elif isinstance(pt, (list, tuple)) and len(pt) == 2:
                x_val, y_val = int(round(float(pt[0]))), int(round(float(pt[1])))
            else:
                raise ConfigValidationError(f"Invalid line coordinate point: {pt!r}")
            pts.append({"x": max(0, x_val), "y": max(0, y_val)})
        if pts[0] == pts[1]:
            raise ConfigValidationError("Counting line endpoints A and B must not be identical.")
        return pts

    @staticmethod
    def _normalize_clip_key(source_uri: str | None, repo_root: Path) -> str:
        raw = str(source_uri or "").strip()
        if not raw or raw.lower().startswith("rtsp://"):
            return ""
        try:
            norm = normalize_source_uri(raw, repo_root=repo_root)
            return "" if norm == "rtsp" else norm
        except ValueError:
            return ""

    def _apply_counting_line_updates(
        self,
        session: Session,
        *,
        camera_id: int | None = None,
        line_coords: Any = None,
        in_dir: Any = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
        line_name: str | None = None,
    ) -> list[CountingLineSpec]:
        if (
            line_coords is None
            and in_dir is None
            and frame_width is None
            and frame_height is None
        ):
            return []
        eff_cam_id = (
            int(camera_id) if camera_id is not None else int(self.ctx.orchestrator.camera_id)
        )
        repo = AnalyticsRepository(session)
        lines = repo.list_active_counting_lines(eff_cam_id)
        if not lines:
            return []
        primary = lines[0]
        if frame_width is not None:
            fw = int(frame_width)
            if fw <= 0:
                raise ConfigValidationError("frame_width must be > 0.")
            primary.frame_width = fw
        if frame_height is not None:
            fh = int(frame_height)
            if fh <= 0:
                raise ConfigValidationError("frame_height must be > 0.")
            primary.frame_height = fh
        if line_coords is not None:
            pts = self._validate_two_points(line_coords)
            primary.coordinates = [
                {
                    "x": min(int(primary.frame_width), pts[0]["x"]),
                    "y": min(int(primary.frame_height), pts[0]["y"]),
                },
                {
                    "x": min(int(primary.frame_width), pts[1]["x"]),
                    "y": min(int(primary.frame_height), pts[1]["y"]),
                },
            ]
        if in_dir is not None:
            if in_dir not in {"positive", "negative"}:
                raise ConfigValidationError("in_direction must be 'positive' or 'negative'.")
            primary.in_direction = str(in_dir)
        if line_name:
            primary.name = str(line_name).strip()[:64] or primary.name
        session.flush()
        return [
            counting_line_row_to_spec(r, repo_root=self.ctx.repo_root)
            for r in lines
        ]

    def get_counting_line_for_source(
        self,
        *,
        source_uri: str | None = None,
        camera_id: int | None = None,
    ) -> dict[str, Any]:
        """Resolve effective counting line (`clip` override if present, else `camera` default) (`[REQ-015-09]`)."""
        eff_cam_id = (
            int(camera_id) if camera_id is not None else int(self.ctx.orchestrator.camera_id)
        )
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            cam = repo.get_active_camera(eff_cam_id) or repo.get_first_active_camera()
            if cam is not None:
                eff_cam_id = int(cam.camera_id)
            cam_lines = repo.list_active_counting_lines(eff_cam_id)
            if cam_lines:
                ln0 = cam_lines[0]
                cam_default = {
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
            else:
                cam_default = {
                    "line_id": 1,
                    "name": "main_gate_line",
                    "frame_width": 1280,
                    "frame_height": 720,
                    "coordinates": [{"x": 150, "y": 420}, {"x": 1130, "y": 420}],
                    "in_direction": "negative",
                }

        clip_key = self._normalize_clip_key(source_uri, self.ctx.repo_root)
        src_fw: int | None = None
        src_fh: int | None = None
        if clip_key:
            try:
                hmeta = probe_video_header(self.ctx.resolve_repo_rel_path(clip_key))
                src_fw, src_fh = int(hmeta["width"]), int(hmeta["height"])
            except Exception:
                pass
        with self.ctx.state_lock:
            overrides = self._load_clip_line_overrides()
        clip_ovr = overrides.get(clip_key) if clip_key else None
        if clip_ovr is not None:
            eff_line = {
                "line_id": int(cam_default["line_id"]),
                "name": str(clip_ovr.get("name") or cam_default["name"]),
                "frame_width": int(clip_ovr["frame_width"]),
                "frame_height": int(clip_ovr["frame_height"]),
                "coordinates": list(clip_ovr["coordinates"]),
                "in_direction": str(clip_ovr["in_direction"]),
            }
            return {
                "scope": "clip",
                "has_clip_override": True,
                "camera_id": eff_cam_id,
                "source_uri": clip_key,
                "source_frame_width": src_fw or int(clip_ovr["frame_width"]),
                "source_frame_height": src_fh or int(clip_ovr["frame_height"]),
                "line": eff_line,
                "camera_default": cam_default,
            }
        return {
            "scope": "camera",
            "has_clip_override": False,
            "camera_id": eff_cam_id,
            "source_uri": clip_key or redact_stream_uri(str(source_uri or "")),
            "source_frame_width": src_fw or int(cam_default["frame_width"]),
            "source_frame_height": src_fh or int(cam_default["frame_height"]),
            "line": cam_default,
            "camera_default": cam_default,
        }

    def apply_source_counting_lines(
        self,
        *,
        source_uri: str | None = None,
        camera_id: int | None = None,
    ) -> list[CountingLineSpec]:
        """Resolve and apply effective `CountingLineSpec`s for `(camera_id, source_uri)` onto `orchestrator`."""
        eff_cam_id = (
            int(camera_id) if camera_id is not None else int(self.ctx.orchestrator.camera_id)
        )
        resolved = self.get_counting_line_for_source(source_uri=source_uri, camera_id=eff_cam_id)
        ln = resolved["line"]
        spec = CountingLineSpec(
            line_id=int(ln["line_id"]),
            name=str(ln["name"]),
            frame_width=int(ln["frame_width"]),
            frame_height=int(ln["frame_height"]),
            coordinates=(
                (int(ln["coordinates"][0]["x"]), int(ln["coordinates"][0]["y"])),
                (int(ln["coordinates"][1]["x"]), int(ln["coordinates"][1]["y"])),
            ),
            in_direction=str(ln["in_direction"]),
        )
        if eff_cam_id != self.ctx.orchestrator.camera_id:
            with self.ctx.db_scope() as session:
                cam = AnalyticsRepository(session).get_active_camera(eff_cam_id)
                cam_name = cam.name if cam is not None else self.ctx.orchestrator.camera_name
            self.ctx.orchestrator.switch_camera_context(
                camera_id=eff_cam_id, camera_name=cam_name, specs=[spec]
            )
        else:
            self.ctx.orchestrator.update_counting_lines([spec])
        return [spec]

    apply_effective_counting_line_for_source = apply_source_counting_lines

    def update_counting_lines(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Update per-camera default or per-clip override counting line with exact `(frame_width, frame_height)` (`[REQ-015-09]`)."""
        scope = str(payload.get("scope") or "camera").strip().lower()
        if scope not in {"camera", "clip"}:
            raise ConfigValidationError("scope must be 'camera' or 'clip'.")

        raw_cam_id = payload.get("camera_id")
        cam_id = (
            int(raw_cam_id)
            if raw_cam_id not in (None, "")
            else int(self.ctx.orchestrator.camera_id)
        )
        source_uri = str(payload.get("source_uri") or "").strip() or None
        clear_override = bool(payload.get("clear_override", False))

        raw_fw = payload.get("frame_width")
        raw_fh = payload.get("frame_height")
        line_coords = payload.get("line_coordinates")
        if line_coords is None:
            line_coords = payload.get("coordinates")
        in_dir = payload.get("in_direction")
        line_name = str(payload.get("name") or "").strip() or None

        if (
            line_coords is None
            and in_dir is None
            and isinstance(payload.get("lines"), list)
            and payload["lines"]
        ):
            first_line = payload["lines"][0]
            if isinstance(first_line, dict):
                line_coords = first_line.get("coordinates") or first_line.get("line_coordinates")
                in_dir = first_line.get("in_direction")
                line_name = line_name or (str(first_line.get("name") or "").strip() or None)
                if raw_fw is None:
                    raw_fw = first_line.get("frame_width")
                if raw_fh is None:
                    raw_fh = first_line.get("frame_height")

        fw = int(raw_fw) if raw_fw not in (None, "") else None
        fh = int(raw_fh) if raw_fh not in (None, "") else None

        if scope == "clip":
            clip_key = self._normalize_clip_key(source_uri, self.ctx.repo_root)
            if not clip_key:
                raise ConfigValidationError(
                    "A repository-relative clip source_uri is required for scope='clip'."
                )
            base_info = (
                None
                if clear_override
                else self.get_counting_line_for_source(
                    source_uri=clip_key, camera_id=cam_id
                )["line"]
            )
            with self.ctx.state_lock:
                overrides = self._load_clip_line_overrides()
                if clear_override:
                    overrides.pop(clip_key, None)
                    self._save_clip_line_overrides(overrides)
                else:
                    assert base_info is not None
                    eff_fw = fw if fw is not None else int(base_info["frame_width"])
                    eff_fh = fh if fh is not None else int(base_info["frame_height"])
                    if eff_fw <= 0 or eff_fh <= 0:
                        raise ConfigValidationError("frame_width and frame_height must be > 0.")
                    eff_pts = (
                        self._validate_two_points(line_coords)
                        if line_coords is not None
                        else list(base_info["coordinates"])
                    )
                    eff_pts = [
                        {"x": min(eff_fw, eff_pts[0]["x"]), "y": min(eff_fh, eff_pts[0]["y"])},
                        {"x": min(eff_fw, eff_pts[1]["x"]), "y": min(eff_fh, eff_pts[1]["y"])},
                    ]
                    eff_dir = str(in_dir or base_info["in_direction"])
                    if eff_dir not in {"positive", "negative"}:
                        raise ConfigValidationError("in_direction must be 'positive' or 'negative'.")
                    overrides[clip_key] = {
                        "name": line_name or base_info["name"],
                        "frame_width": eff_fw,
                        "frame_height": eff_fh,
                        "coordinates": eff_pts,
                        "in_direction": eff_dir,
                    }
                    self._save_clip_line_overrides(overrides)

            resolved_after = self.get_counting_line_for_source(
                source_uri=clip_key, camera_id=cam_id
            )
            snap = self.ctx.orchestrator.get_snapshot()
            if not snap.source_uri or snap.source_uri == clip_key:
                self.apply_source_counting_lines(source_uri=clip_key, camera_id=cam_id)
            return {
                "status": "updated",
                "scope": resolved_after["scope"],
                "has_clip_override": resolved_after["has_clip_override"],
                "lines": 1,
                "frame_width": resolved_after["line"]["frame_width"],
                "frame_height": resolved_after["line"]["frame_height"],
                "in_direction": resolved_after["line"]["in_direction"],
                "line": resolved_after["line"],
            }

        if line_coords is None and in_dir is None and fw is None and fh is None:
            raise ConfigValidationError(
                "Provide line_coordinates, in_direction, or frame dimensions."
            )
        with self.ctx.db_scope() as session:
            updated_specs = self._apply_counting_line_updates(
                session,
                camera_id=cam_id,
                line_coords=line_coords,
                in_dir=in_dir,
                frame_width=fw,
                frame_height=fh,
                line_name=line_name,
            )
        if updated_specs and cam_id == self.ctx.orchestrator.camera_id:
            self.ctx.orchestrator.update_counting_lines(updated_specs)
        resolved_cam = self.get_counting_line_for_source(camera_id=cam_id)
        return {
            "status": "updated",
            "scope": "camera",
            "has_clip_override": False,
            "lines": len(updated_specs),
            "frame_width": resolved_cam["line"]["frame_width"],
            "frame_height": resolved_cam["line"]["frame_height"],
            "in_direction": resolved_cam["line"]["in_direction"],
            "line": resolved_cam["line"],
        }
