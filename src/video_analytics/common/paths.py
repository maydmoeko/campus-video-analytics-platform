"""Centralized repository & runtime path resolution (`[REQ-011-06]`)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re


def get_repo_root() -> Path:
    """Return the canonical resolved repository root containing `src/video_analytics`."""
    return Path(__file__).resolve().parents[3]


def lifecycle_override_path(repo_root: str | Path | None = None) -> Path:
    """Return the gitignored runtime lifecycle override YAML path (`data/runtime/lifecycle.override.yaml`)."""
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    return root / "data" / "runtime" / "lifecycle.override.yaml"


_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_RESERVED_MEDIA_ROOT_DIRS = frozenset(
    {
        ".git",
        ".github",
        ".venv",
        "venv",
        "configs",
        "src",
        "scripts",
        "tests",
        "migrations",
        "docker",
        "docs",
        "models",
        "experiments",
    }
)


def _read_dotenv_mapping(env_file: str | Path, *, interpolate: bool = True) -> dict[str, str | None]:
    """Read `.env` entries respecting `CVA_IGNORE_DOTENV_FILE` without mutating `os.environ`."""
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
    return dict(dotenv_values(resolved, interpolate=interpolate))


def read_dotenv_values(env_file: str | Path) -> dict[str, str | None]:
    """Read key-value pairs from `env_file` without mutating global `os.environ`."""
    return _read_dotenv_mapping(env_file, interpolate=True)


def normalize_configured_rel_path(
    raw_val: str | Path,
    *,
    var_name: str = "path",
    reject_reserved: bool = True,
) -> str:
    """Validate and normalize an env-configured repo-relative POSIX path."""
    raw = str(raw_val or "").strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    raw = raw.rstrip("/")
    parts = Path(raw).parts
    if (
        not raw
        or raw == "."
        or "\x00" in raw
        or raw.startswith("/")
        or ":" in raw
        or ".." in parts
    ):
        raise ValueError(f"Unsafe or non-relative path in {var_name}: {raw_val!r}")
    top = parts[0].lower() if parts else ""
    if reject_reserved and (top in _RESERVED_MEDIA_ROOT_DIRS or top.startswith(".env")):
        raise ValueError(
            f"{var_name} cannot target reserved repository directory {parts[0]!r}: {raw_val!r}"
        )
    return raw


def _expand_env_placeholders(raw: str, lookup: dict[str, str]) -> str:
    cur = raw
    for _ in range(4):
        updated = _ENV_PLACEHOLDER_RE.sub(
            lambda m: lookup.get(m.group(1)) or (m.group(2) if m.group(2) is not None else ""),
            cur,
        )
        if updated == cur:
            break
        cur = updated
    return cur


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
    """Typed path helper bound to `repo_root` with `.env` / `os.environ` dataset & media resolution (`[REQ-013-01]`)."""

    repo_root: Path

    def __init__(self, repo_root: str | Path | None = None) -> None:
        resolved = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
        object.__setattr__(self, "repo_root", resolved)

    def _raw_env_map(self) -> dict[str, str]:
        dotenv_raw = _read_dotenv_mapping(self.env_file, interpolate=False)
        merged: dict[str, str] = {
            str(k): str(v) for k, v in dotenv_raw.items() if v is not None
        }
        for k, v in os.environ.items():
            if k.startswith("CVA_") and v is not None:
                merged[k] = str(v)
        return merged

    def _resolve_rel_setting(
        self,
        var_name: str,
        default_rel: str,
        resolved_vars: dict[str, str],
        raw_env: dict[str, str],
    ) -> str:
        raw_val = (os.environ.get(var_name) or "").strip()
        if not raw_val:
            raw_val = (raw_env.get(var_name) or "").strip()
        if not raw_val:
            return default_rel
        lookup = {**raw_env, **resolved_vars}
        expanded = _expand_env_placeholders(raw_val, lookup)
        return normalize_configured_rel_path(expanded, var_name=var_name)

    def _resolved_tree(self) -> dict[str, str]:
        raw_env = self._raw_env_map()
        resolved: dict[str, str] = {}

        data_rel = self._resolve_rel_setting("CVA_DATA_DIR", "data", resolved, raw_env)
        resolved["CVA_DATA_DIR"] = data_rel

        resolved["CVA_RUNTIME_DIR"] = f"{data_rel}/runtime"
        resolved["CVA_RAW_UPLOADS_DIR"] = self._resolve_rel_setting(
            "CVA_RAW_UPLOADS_DIR", f"{data_rel}/raw/uploads", resolved, raw_env
        )
        resolved["CVA_INTERIM_DIR"] = self._resolve_rel_setting(
            "CVA_INTERIM_DIR", f"{data_rel}/interim", resolved, raw_env
        )
        resolved["CVA_TRACKING_GT_DIR"] = self._resolve_rel_setting(
            "CVA_TRACKING_GT_DIR", f"{data_rel}/tracking_gt", resolved, raw_env
        )
        resolved["CVA_ANNOTATIONS_DIR"] = self._resolve_rel_setting(
            "CVA_ANNOTATIONS_DIR", f"{data_rel}/annotations", resolved, raw_env
        )
        datasets_rel = self._resolve_rel_setting(
            "CVA_DATASETS_DIR", f"{data_rel}/datasets", resolved, raw_env
        )
        resolved["CVA_DATASETS_DIR"] = datasets_rel

        active_ds_rel = self._resolve_rel_setting(
            "CVA_ACTIVE_DATASET_DIR", f"{datasets_rel}/campus6", resolved, raw_env
        )
        resolved["CVA_ACTIVE_DATASET_DIR"] = active_ds_rel

        resolved["CVA_DATASET_YAML"] = self._resolve_rel_setting(
            "CVA_DATASET_YAML", f"{active_ds_rel}/data.yaml", resolved, raw_env
        )
        resolved["CVA_DATASET_IMAGES_DIR"] = self._resolve_rel_setting(
            "CVA_DATASET_IMAGES_DIR", f"{active_ds_rel}/images", resolved, raw_env
        )
        resolved["CVA_DATASET_LABELS_DIR"] = self._resolve_rel_setting(
            "CVA_DATASET_LABELS_DIR", f"{active_ds_rel}/labels", resolved, raw_env
        )
        splits_rel = self._resolve_rel_setting(
            "CVA_DATASET_SPLITS_DIR", f"{active_ds_rel}/splits", resolved, raw_env
        )
        resolved["CVA_DATASET_SPLITS_DIR"] = splits_rel

        resolved["CVA_TRAIN_SPLIT_PATH"] = self._resolve_rel_setting(
            "CVA_TRAIN_SPLIT_PATH", f"{splits_rel}/train.txt", resolved, raw_env
        )
        resolved["CVA_VAL_SPLIT_PATH"] = self._resolve_rel_setting(
            "CVA_VAL_SPLIT_PATH", f"{splits_rel}/val.txt", resolved, raw_env
        )
        resolved["CVA_TEST_SPLIT_PATH"] = self._resolve_rel_setting(
            "CVA_TEST_SPLIT_PATH", f"{splits_rel}/test.txt", resolved, raw_env
        )
        return resolved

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
    def data_rel(self) -> str:
        return self._resolved_tree()["CVA_DATA_DIR"]

    @property
    def data_dir(self) -> Path:
        return self.repo_root / self.data_rel

    @property
    def runtime_dir(self) -> Path:
        return self.repo_root / self._resolved_tree()["CVA_RUNTIME_DIR"]

    @property
    def lifecycle_override_yaml(self) -> Path:
        return self.runtime_dir / "lifecycle.override.yaml"

    @property
    def raw_videos_rel_dirs(self) -> tuple[str, ...]:
        resolved = self._resolved_tree()
        raw_env = self._raw_env_map()
        raw_spec = (
            (os.environ.get("CVA_RAW_VIDEOS_DIRS") or "").strip()
            or (os.environ.get("CVA_RAW_VIDEOS_DIR") or "").strip()
            or (raw_env.get("CVA_RAW_VIDEOS_DIRS") or "").strip()
            or (raw_env.get("CVA_RAW_VIDEOS_DIR") or "").strip()
        )
        if not raw_spec:
            data_rel = resolved["CVA_DATA_DIR"]
            return (f"{data_rel}/datasets/video_records", f"{data_rel}/raw/video_records")
        lookup = {**raw_env, **resolved}
        var_used = (
            "CVA_RAW_VIDEOS_DIRS"
            if (os.environ.get("CVA_RAW_VIDEOS_DIRS") or raw_env.get("CVA_RAW_VIDEOS_DIRS"))
            else "CVA_RAW_VIDEOS_DIR"
        )
        out: list[str] = []
        for token in raw_spec.split(","):
            tok = token.strip()
            if not tok:
                continue
            expanded = _expand_env_placeholders(tok, lookup)
            norm = normalize_configured_rel_path(expanded, var_name=var_used)
            if norm not in out:
                out.append(norm)
        if not out:
            raise ValueError(f"{var_used} must specify at least one valid directory.")
        return tuple(out)

    @property
    def raw_videos_dirs(self) -> tuple[Path, ...]:
        return tuple(self.repo_root / rel for rel in self.raw_videos_rel_dirs)

    @property
    def primary_raw_videos_rel(self) -> str:
        return self.raw_videos_rel_dirs[0]

    @property
    def primary_raw_videos_dir(self) -> Path:
        return self.repo_root / self.primary_raw_videos_rel

    @property
    def raw_uploads_rel(self) -> str:
        return self._resolved_tree()["CVA_RAW_UPLOADS_DIR"]

    @property
    def raw_uploads_dir(self) -> Path:
        return self.repo_root / self.raw_uploads_rel

    @property
    def interim_rel(self) -> str:
        return self._resolved_tree()["CVA_INTERIM_DIR"]

    @property
    def interim_dir(self) -> Path:
        return self.repo_root / self.interim_rel

    @property
    def tracking_gt_rel(self) -> str:
        return self._resolved_tree()["CVA_TRACKING_GT_DIR"]

    @property
    def tracking_gt_dir(self) -> Path:
        return self.repo_root / self.tracking_gt_rel

    @property
    def annotations_rel(self) -> str:
        return self._resolved_tree()["CVA_ANNOTATIONS_DIR"]

    @property
    def annotations_dir(self) -> Path:
        return self.repo_root / self.annotations_rel

    @property
    def datasets_rel(self) -> str:
        return self._resolved_tree()["CVA_DATASETS_DIR"]

    @property
    def datasets_dir(self) -> Path:
        return self.repo_root / self.datasets_rel

    @property
    def active_dataset_rel(self) -> str:
        return self._resolved_tree()["CVA_ACTIVE_DATASET_DIR"]

    @property
    def active_dataset_dir(self) -> Path:
        return self.repo_root / self.active_dataset_rel

    @property
    def campus6_dir(self) -> Path:
        """Backward-compatible alias for `active_dataset_dir`."""
        return self.active_dataset_dir

    @property
    def dataset_yaml_rel(self) -> str:
        return self._resolved_tree()["CVA_DATASET_YAML"]

    @property
    def dataset_yaml(self) -> Path:
        return self.repo_root / self.dataset_yaml_rel

    @property
    def dataset_images_rel(self) -> str:
        return self._resolved_tree()["CVA_DATASET_IMAGES_DIR"]

    @property
    def dataset_images_dir(self) -> Path:
        return self.repo_root / self.dataset_images_rel

    @property
    def dataset_labels_rel(self) -> str:
        return self._resolved_tree()["CVA_DATASET_LABELS_DIR"]

    @property
    def dataset_labels_dir(self) -> Path:
        return self.repo_root / self.dataset_labels_rel

    @property
    def dataset_splits_rel(self) -> str:
        return self._resolved_tree()["CVA_DATASET_SPLITS_DIR"]

    @property
    def dataset_splits_dir(self) -> Path:
        return self.repo_root / self.dataset_splits_rel

    @property
    def train_split_rel(self) -> str:
        return self._resolved_tree()["CVA_TRAIN_SPLIT_PATH"]

    @property
    def train_split_path(self) -> Path:
        return self.repo_root / self.train_split_rel

    @property
    def val_split_rel(self) -> str:
        return self._resolved_tree()["CVA_VAL_SPLIT_PATH"]

    @property
    def val_split_path(self) -> Path:
        return self.repo_root / self.val_split_rel

    @property
    def test_split_rel(self) -> str:
        return self._resolved_tree()["CVA_TEST_SPLIT_PATH"]

    @property
    def test_split_path(self) -> Path:
        return self.repo_root / self.test_split_rel

    def split_rel(self, split_name: str) -> str:
        norm = str(split_name or "").strip().lower()
        tree = self._resolved_tree()
        mapping = {
            "train": tree["CVA_TRAIN_SPLIT_PATH"],
            "val": tree["CVA_VAL_SPLIT_PATH"],
            "test": tree["CVA_TEST_SPLIT_PATH"],
        }
        if norm not in mapping:
            raise ValueError(f"Unsupported dataset split {split_name!r}; expected train, val, or test.")
        return mapping[norm]

    def split_path(self, split_name: str) -> Path:
        return self.repo_root / self.split_rel(split_name)

    def split_rel_for_data_yaml(self, split_name: str) -> str:
        """Return split path relative to `active_dataset_dir` for YOLO `data.yaml`."""
        return os.path.relpath(self.split_path(split_name), self.active_dataset_dir).replace("\\", "/")

    def media_prefixes(self) -> tuple[str, ...]:
        """Return normalized trailing-slash repo-relative prefixes allowed for vault media streaming."""
        tree = self._resolved_tree()
        raw_prefixes = [
            "data/raw/",
            "data/datasets/",
            "data/interim/",
            "data/tracking_gt/",
            f"{tree['CVA_DATA_DIR']}/raw/",
            *(f"{rel}/" for rel in self.raw_videos_rel_dirs),
            f"{tree['CVA_RAW_UPLOADS_DIR']}/",
            f"{tree['CVA_INTERIM_DIR']}/",
            f"{tree['CVA_TRACKING_GT_DIR']}/",
            f"{tree['CVA_DATASETS_DIR']}/",
            f"{tree['CVA_ACTIVE_DATASET_DIR']}/",
            f"{tree['CVA_DATASET_IMAGES_DIR']}/",
        ]
        deduped: list[str] = []
        for pref in raw_prefixes:
            if pref not in deduped:
                deduped.append(pref)
        return tuple(deduped)

    def allowed_media_roots(self) -> tuple[Path, ...]:
        """Return filesystem roots authorized for `DataVaultService` media resolution."""
        return (
            self.repo_root,
            self.data_dir.resolve(),
            *(d.resolve() for d in self.raw_videos_dirs),
            self.raw_uploads_dir.resolve(),
            self.interim_dir.resolve(),
            self.tracking_gt_dir.resolve(),
            self.datasets_dir.resolve(),
            self.active_dataset_dir.resolve(),
            self.dataset_images_dir.resolve(),
        )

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
    "normalize_configured_rel_path",
    "read_dotenv_values",
    "resolve_config_workspace_root",
    "resolve_dataset_repo_root",
    "resolve_dataset_roots",
    "resolve_rel_path",
    "to_repo_relative",
]
