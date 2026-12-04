"""Centralized repository & runtime path resolution (`[REQ-011-06]`)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def get_repo_root() -> Path:
    """Return the canonical resolved repository root containing `src/video_analytics`."""
    return Path(__file__).resolve().parents[3]


def lifecycle_override_path(repo_root: str | Path | None = None) -> Path:
    """Return the gitignored runtime lifecycle override YAML path (`data/runtime/lifecycle.override.yaml`)."""
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    return root / "data" / "runtime" / "lifecycle.override.yaml"


def read_dotenv_values(env_file: str | Path) -> dict[str, str | None]:
    """Read key-value pairs from `env_file` without mutating global `os.environ`."""
    from dotenv import dotenv_values

    lex_abs = os.path.abspath(env_file)
    resolved = Path(env_file).resolve()
    ignored = os.environ.get("CVA_IGNORE_DOTENV_FILE", "").strip()
    if ignored:
        try:
            if lex_abs == os.path.abspath(ignored) or resolved == Path(ignored).resolve():
                return {}
        except OSError:
            if lex_abs == os.path.abspath(ignored):
                return {}
    if not resolved.is_file():
        return {}
    return dict(dotenv_values(resolved))


def resolve_config_workspace_root(
    config_path: str | Path,
    default_root: str | Path | None = None,
) -> Path:
    """Resolve the workspace or repository root owning a YAML configuration file."""
    resolved = Path(config_path).resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    if resolved.parent.name == "runtime" and resolved.parent.parent.name == "data":
        return resolved.parent.parent.parent
    for anc in resolved.parents:
        if _has_workspace_marker(anc):
            return anc
    fallback = Path(default_root).resolve() if default_root is not None else get_repo_root()
    if resolved.is_relative_to(fallback):
        return fallback
    return resolved.parent


def _has_workspace_marker(candidate: Path) -> bool:
    """Return True if `candidate` contains repository or isolated-workspace markers."""
    if (
        (candidate / "pyproject.toml").is_file()
        or (candidate / ".git").exists()
        or (candidate / "src" / "video_analytics").is_dir()
    ):
        return True
    cfg_dir = candidate / "configs"
    return cfg_dir.is_dir() and any(
        (cfg_dir / name).is_file()
        for name in ("model.yaml", "lifecycle.yaml", "db.yaml", "counting_lines.yaml")
    )


def _align_dataset_to_root(dataset_dir: str | Path, root: Path) -> Path | None:
    """Return `dataset_dir` anchored inside `root` while preserving inner dataset symlinks."""
    root_res = root.resolve()
    ds_res = Path(dataset_dir).resolve()
    if ds_res.is_relative_to(root_res):
        return ds_res

    cur = Path(os.path.abspath(dataset_dir))
    root_lex = Path(os.path.abspath(root))
    tail: list[str] = []
    while True:
        if cur == root_lex or (not cur.is_symlink() and cur.resolve() == root_res):
            return root_res.joinpath(*reversed(tail)) if tail else root_res
        if cur.parent == cur:
            return None
        tail.append(cur.name)
        cur = cur.parent


def resolve_dataset_roots(
    dataset_dir: str | Path,
    repo_root: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve `(dataset_dir_aligned, repo_root)` without fixed depth assumptions.

    Supports explicit `repo_root`, manifest-anchored paths (`splits/*.txt` / `data.yaml`,
    including dataset-self-relative `path: .` / `images/...`), workspace markers,
    `<ws>/data/datasets/...` test workspaces, and symlinked dataset storage mounts.
    """
    if repo_root is not None:
        explicit_root = Path(repo_root).resolve()
        aligned = _align_dataset_to_root(dataset_dir, explicit_root)
        return (aligned if aligned is not None else Path(dataset_dir).resolve()), explicit_root

    lex_ds = Path(os.path.abspath(dataset_dir))
    res_ds = Path(dataset_dir).resolve()
    ds_views: tuple[Path, ...] = (lex_ds, res_ds) if res_ds != lex_ds else (lex_ds,)

    splits_dir = lex_ds / "splits"
    if splits_dir.is_dir():
        for sp_name in ("train", "val", "test"):
            sp_file = splits_dir / f"{sp_name}.txt"
            if not sp_file.is_file():
                continue
            try:
                first_entry = next(
                    (
                        ln.strip().replace("\\", "/")
                        for ln in sp_file.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ),
                    "",
                )
            except OSError:
                first_entry = ""
            while first_entry.startswith("./"):
                first_entry = first_entry[2:]
            if (
                not first_entry
                or first_entry.startswith("/")
                or ":" in first_entry
                or ".." in Path(first_entry).parts
            ):
                continue
            for view in ds_views:
                for anc in (view, *view.parents):
                    cand_file = anc / first_entry
                    if cand_file.is_file() and cand_file.resolve().is_relative_to(res_ds):
                        anc_res = anc.resolve()
                        aligned = _align_dataset_to_root(dataset_dir, anc_res) or res_ds
                        return aligned, anc_res
            if "/images/" in first_entry:
                ds_prefix = first_entry.split("/images/", 1)[0]
                for view in ds_views:
                    for anc in view.parents:
                        anc_res = anc.resolve()
                        aligned = _align_dataset_to_root(dataset_dir, anc_res)
                        if aligned is not None and aligned.relative_to(anc_res).as_posix() == ds_prefix:
                            return aligned, anc_res

    raw_path_is_dot = False
    data_yaml = lex_ds / "data.yaml"
    if data_yaml.is_file():
        try:
            import yaml

            raw_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                raw_orig = str(raw_cfg.get("path") or "").strip().replace("\\", "/")
                if raw_orig in {".", "./"}:
                    raw_path_is_dot = True
                elif Path(raw_orig).is_absolute():
                    abs_root = Path(raw_orig).resolve()
                    aligned = _align_dataset_to_root(dataset_dir, abs_root)
                    if aligned is not None:
                        return aligned, abs_root
                else:
                    raw_path = raw_orig
                    while raw_path.startswith("./"):
                        raw_path = raw_path[2:]
                    raw_path = raw_path.rstrip("/")
                    if (
                        raw_path
                        and raw_path != "."
                        and not raw_path.startswith("/")
                        and ":" not in raw_path
                        and ".." not in Path(raw_path).parts
                    ):
                        for view in ds_views:
                            for anc in view.parents:
                                anc_res = anc.resolve()
                                aligned = _align_dataset_to_root(dataset_dir, anc_res)
                                if (
                                    aligned is not None
                                    and aligned.relative_to(anc_res).as_posix() == raw_path
                                ):
                                    return aligned, anc_res
        except Exception:
            pass

    for view in ds_views:
        for anc in view.parents:
            anc_res = anc.resolve()
            if _has_workspace_marker(anc_res):
                aligned = _align_dataset_to_root(dataset_dir, anc_res)
                if aligned is not None and aligned != anc_res:
                    return aligned, anc_res

    for view in ds_views:
        for anc in view.parents:
            if (
                anc.name == "datasets"
                and anc.parent.name == "data"
                and anc.parent.parent != anc.parent
            ):
                ws_res = anc.parent.parent.resolve()
                aligned = _align_dataset_to_root(dataset_dir, ws_res)
                if aligned is not None:
                    return aligned, ws_res

    if raw_path_is_dot:
        return res_ds, res_ds

    canonical_root = get_repo_root()
    aligned_canon = _align_dataset_to_root(dataset_dir, canonical_root)
    if aligned_canon is not None and aligned_canon != canonical_root:
        return aligned_canon, canonical_root

    fallback_root = lex_ds.parent.resolve()
    aligned_fb = _align_dataset_to_root(dataset_dir, fallback_root) or res_ds
    return aligned_fb, fallback_root


def resolve_dataset_repo_root(
    dataset_dir: str | Path,
    repo_root: str | Path | None = None,
) -> Path:
    """Resolve the repository or workspace root owning `dataset_dir` without fixed depth assumptions."""
    return resolve_dataset_roots(dataset_dir, repo_root)[1]


def resolve_rel_path(
    rel_path: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Resolve `rel_path` strictly inside `repo_root` (rejecting absolute/traversal paths)."""
    raw = str(rel_path or "").strip().replace("\\", "/")
    if not raw or raw.startswith("/") or ":" in raw or ".." in Path(raw).parts:
        raise ValueError(f"Unsafe or non-relative path: {rel_path!r}")
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    resolved = (root / raw).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes repository root: {rel_path!r}") from exc
    return resolved


def to_repo_relative(
    path_val: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> str:
    """Normalize `path_val` to a POSIX relative path strictly inside `repo_root`."""
    raw = str(path_val or "").strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    if not raw or raw == ".":
        raise ValueError(f"Unsafe or empty repository-relative path: {path_val!r}")

    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    if not raw.startswith("/") and ":" not in raw and ".." not in Path(raw).parts:
        candidate = (root / raw).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Path escapes repository root via symlink: {path_val}"
            ) from exc
        return raw

    resolved = Path(path_val).resolve()
    try:
        rel_posix = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"Path must reside inside repository root for portable storage: {path_val}"
        ) from exc
    if not rel_posix or rel_posix == ".":
        raise ValueError(f"Path must reference a file/subpath inside repo_root: {path_val!r}")
    return rel_posix


@dataclass(frozen=True)
class ProjectPaths:
    """Typed path helper bound to an explicit or default `repo_root`."""

    repo_root: Path

    def __init__(self, repo_root: str | Path | None = None) -> None:
        resolved = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
        object.__setattr__(self, "repo_root", resolved)

    @property
    def env_file(self) -> Path:
        return self.repo_root / ".env"

    @property
    def configs_dir(self) -> Path:
        return self.repo_root / "configs"

    @property
    def model_yaml(self) -> Path:
        return self.configs_dir / "model.yaml"

    @property
    def tracking_yaml(self) -> Path:
        return self.configs_dir / "tracking.yaml"

    @property
    def counting_lines_yaml(self) -> Path:
        return self.configs_dir / "counting_lines.yaml"

    @property
    def db_yaml(self) -> Path:
        return self.configs_dir / "db.yaml"

    @property
    def lifecycle_yaml(self) -> Path:
        return self.configs_dir / "lifecycle.yaml"

    @property
    def data_dir(self) -> Path:
        return self.repo_root / "data"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtime"

    @property
    def lifecycle_override_yaml(self) -> Path:
        return self.runtime_dir / "lifecycle.override.yaml"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def campus6_dir(self) -> Path:
        return self.datasets_dir / "campus6"

    @property
    def models_dir(self) -> Path:
        return self.repo_root / "models"

    @property
    def training_dir(self) -> Path:
        return self.models_dir / "training"

    @property
    def weights_dir(self) -> Path:
        return self.models_dir / "weights"


__all__ = [
    "ProjectPaths",
    "get_repo_root",
    "lifecycle_override_path",
    "read_dotenv_values",
    "resolve_config_workspace_root",
    "resolve_dataset_repo_root",
    "resolve_dataset_roots",
    "resolve_rel_path",
    "to_repo_relative",
]
