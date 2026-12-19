"""Dashboard service facade for Dataset Explorer (`[REQ-015-08]`)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from video_analytics.dataset.explorer import (
    build_explorer_tree,
    create_explorer_thumbnail,
    inspect_explorer_node,
    resolve_explorer_media_path,
)

if TYPE_CHECKING:
    from video_analytics.dashboard.services.context import ServiceContext
    from video_analytics.dashboard.services.routing_service import ModelRoutingService


class DatasetExplorerMixin:
    """Thin service mixin exposing Dataset Studio file-explorer operations."""

    ctx: ServiceContext
    routing: ModelRoutingService

    def build_dataset_explorer_tree(self, *, folders_only: bool = True) -> dict[str, Any]:
        """Build Dataset Studio file-explorer hierarchy across all 6 project roots (`[REQ-015-08]`)."""
        return build_explorer_tree(
            self.ctx.repo_root, self.ctx.paths, folders_only=folders_only
        )

    get_explorer_tree = build_dataset_explorer_tree

    def inspect_dataset_explorer_node(
        self,
        node_path: str = "",
        *,
        virtual_split: str = "",
        page: int = 1,
        per_page: int = 60,
        q: str = "",
        sort: str = "name_asc",
    ) -> dict[str, Any]:
        """Inspect a confined directory, virtual split, image+boxes, video, weight, or text manifest (`[REQ-015-08]`)."""
        det_models = self.routing.get_model_routing_context().get("detector_models", [])
        return inspect_explorer_node(
            self.ctx.repo_root,
            self.ctx.paths,
            node_path,
            virtual_split=virtual_split,
            page=page,
            per_page=per_page,
            q=q,
            sort=sort,
            detector_models=det_models,
        )

    inspect_explorer_node = inspect_dataset_explorer_node

    def resolve_explorer_media_file(self, raw_path: str) -> Path:
        """Resolve a strictly confined image or video file for preview rendering (`[REQ-015-08]`)."""
        return resolve_explorer_media_path(self.ctx.repo_root, self.ctx.paths, raw_path)

    def resolve_explorer_thumb_file(
        self, raw_path: str, *, max_width: int = 320
    ) -> Path:
        """Generate or retrieve a strictly confined thumbnail file (`JPEG` or `.svg`) for Dataset Explorer."""
        return create_explorer_thumbnail(
            self.ctx.repo_root, self.ctx.paths, raw_path, max_width=max_width
        )
