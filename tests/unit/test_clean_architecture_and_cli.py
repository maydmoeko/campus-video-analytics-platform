"""Failing-first (`Red -> Green`) unit tests for `SPEC-011` (`[REQ-011-01..04, 06, 07, 10]`)."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import re
import stat
import sys
import tomllib

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_SQL_QUERY_BUILDERS = frozenset(
    {"select", "delete", "update", "insert", "func", "text"}
)


class TestCleanArchitectureAndDxUnit:
    """Verify domain-split models/repos, SQL boundary, `cva` CLI, packaging, paths, security, and Diátaxis docs."""

    def test_req_011_01_domain_split_models_and_backward_compat(self) -> None:
        """`[REQ-011-01]` `storage/models/{base,rbac,operations,datasets,experiments}.py` register all 21 tables cleanly."""
        models_dir = REPO_ROOT / "src" / "video_analytics" / "storage" / "models"
        assert models_dir.is_dir(), "Expected storage/models/ package directory"
        for mod_name in ("base", "rbac", "operations", "datasets", "experiments", "__init__"):
            assert (models_dir / f"{mod_name}.py").is_file(), f"Missing storage/models/{mod_name}.py"

        base_mod = importlib.import_module("video_analytics.storage.models.base")
        rbac_mod = importlib.import_module("video_analytics.storage.models.rbac")
        ops_mod = importlib.import_module("video_analytics.storage.models.operations")
        ds_mod = importlib.import_module("video_analytics.storage.models.datasets")
        exp_mod = importlib.import_module("video_analytics.storage.models.experiments")
        pkg_mod = importlib.import_module("video_analytics.storage.models")

        assert hasattr(base_mod, "Base") and hasattr(base_mod, "COUNT_VALIDATIONS_VIEW_SQL")
        assert hasattr(rbac_mod, "Role") and hasattr(rbac_mod, "User")
        assert hasattr(ops_mod, "Camera") and hasattr(ops_mod, "DetectionEvent")
        assert hasattr(ds_mod, "Dataset") and hasattr(ds_mod, "AnnotationTask")
        assert hasattr(exp_mod, "TrainingJob") and hasattr(exp_mod, "EvaluationRun")

        expected_tables = {
            "roles",
            "users",
            "edge_devices",
            "object_classes",
            "cameras",
            "model_versions",
            "counting_lines",
            "pipeline_runs",
            "tracks",
            "detection_events",
            "video_sessions",
            "video_clips",
            "datasets",
            "annotators",
            "annotation_tasks",
            "dataset_splits",
            "training_jobs",
            "hardware_configs",
            "evaluation_runs",
            "evaluation_metrics_by_class",
            "count_validations",
        }
        assert set(pkg_mod.Base.metadata.tables.keys()) == expected_tables

    def test_req_011_02_domain_repositories_and_zero_sql_outside_storage(self) -> None:
        """`[REQ-011-02]` `storage/repositories/` splits domains cleanly and zero SQL query builders exist outside `storage/`."""
        repos_dir = REPO_ROOT / "src" / "video_analytics" / "storage" / "repositories"
        assert repos_dir.is_dir(), "Expected storage/repositories/ package directory"
        for mod_name in (
            "base",
            "rbac_repo",
            "operations_repo",
            "dataset_repo",
            "experiment_repo",
            "__init__",
        ):
            assert (repos_dir / f"{mod_name}.py").is_file(), (
                f"Missing storage/repositories/{mod_name}.py"
            )

        from video_analytics.storage.repositories import (
            AnalyticsRepository,
            DatasetRepository,
            ExperimentRepository,
            OperationsRepository,
            RbacRepository,
        )
        from video_analytics.storage.repository import (
            AnalyticsRepository as LegacyAnalyticsRepository,
        )

        assert AnalyticsRepository is LegacyAnalyticsRepository
        assert issubclass(
            AnalyticsRepository,
            (RbacRepository, OperationsRepository, DatasetRepository, ExperimentRepository),
        )

        # AST boundary check: zero SQLAlchemy query builder imports outside src/video_analytics/storage/
        src_pkg = REPO_ROOT / "src" / "video_analytics"
        storage_pkg = (src_pkg / "storage").resolve()
        violations: list[str] = []

        for py_file in sorted(src_pkg.rglob("*.py")):
            if storage_pkg in py_file.resolve().parents:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sqlalchemy"):
                    imported = {alias.name for alias in node.names}
                    bad = imported & FORBIDDEN_SQL_QUERY_BUILDERS
                    if bad:
                        violations.append(f"{rel}:{node.lineno} imports {sorted(bad)} from {node.module}")
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in {"execute", "scalars", "scalar", "query"} and isinstance(
                        node.func.value, ast.Name
                    ) and node.func.value.id in {"session", "db_session", "req_sess"}:
                        violations.append(
                            f"{rel}:{node.lineno} calls {node.func.value.id}.{node.func.attr}() outside storage/"
                        )

        assert violations == [], f"SQL query builders leaked outside storage/: {violations}"

    def test_req_011_03_unified_cva_cli_and_thin_script_shims(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`[REQ-011-03]` `video_analytics.cli:main` dispatches unified `cva` subcommands and all `scripts/*.py` are <= 20 lines."""
        from video_analytics.cli import main as cva_main

        with pytest.raises(SystemExit) as exc_info:
            cva_main(["--help"])
        assert exc_info.value.code == 0
        help_out = capsys.readouterr().out
        for subcmd in (
            "serve",
            "db-init",
            "seed",
            "pipeline",
            "dataset",
            "train",
            "evaluate",
            "encrypt-secret",
            "configure-env",
            "health",
        ):
            assert subcmd in help_out, f"Missing subcommand {subcmd!r} in `cva --help`"

        # Verify `cva health` executes cleanly, probes DB reachability, and outputs JSON
        rc = cva_main(["health"])
        assert rc == 0
        health_out = capsys.readouterr().out
        assert '"gpu_name"' in health_out or '"gpu_target"' in health_out
        assert '"db_reachable"' in health_out

        with pytest.raises(SystemExit) as empty_exc:
            cva_main([])
        assert empty_exc.value.code == 0
        capsys.readouterr()

        bad_rc = cva_main(["nonexistent-subcommand"])
        assert bad_rc == 2
        capsys.readouterr()

        # Verify `cva db-init --no-ensure-db --create-tables` and `cva serve --prod --database-url`
        cli_db = f"sqlite:///{(REPO_ROOT / 'data' / 'runtime' / '_cli_smoke_tmp.db').as_posix()}"
        try:
            init_rc = cva_main(
                ["db-init", "--no-ensure-db", "--create-tables", "--database-url", cli_db]
            )
            assert init_rc == 0
            capsys.readouterr()
        finally:
            for suffix in ("", "-wal", "-shm"):
                p = REPO_ROOT / "data" / "runtime" / f"_cli_smoke_tmp.db{suffix}"
                if p.exists():
                    p.unlink()

        import video_analytics.dashboard.wsgi as wsgi_mod

        captured_wsgi_argv: list[str] = []

        def _fake_wsgi_main(argv: list[str] | None = None) -> int:
            captured_wsgi_argv.extend(argv or [])
            return 0

        orig_wsgi_main = wsgi_mod.main
        wsgi_mod.main = _fake_wsgi_main  # type: ignore[assignment]
        try:
            serve_rc = cva_main(
                [
                    "serve",
                    "--prod",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "5055",
                    "--threads",
                    "4",
                    "--database-url",
                    "sqlite:///custom_prod.db",
                ]
            )
            assert serve_rc == 0
            assert "--database-url" in captured_wsgi_argv
            assert "sqlite:///custom_prod.db" in captured_wsgi_argv
        finally:
            wsgi_mod.main = orig_wsgi_main  # type: ignore[assignment]

        # All 7 scripts/*.py files must be <= 20 lines while preserving legacy imports
        scripts_dir = REPO_ROOT / "scripts"
        expected_scripts = (
            "configure_env.py",
            "encrypt_secret.py",
            "evaluate.py",
            "prepare_dataset.py",
            "run_pipeline.py",
            "seed_db.py",
            "train.py",
        )
        for script_name in expected_scripts:
            sp = scripts_dir / script_name
            assert sp.is_file(), f"Missing {sp}"
            line_count = len(sp.read_text(encoding="utf-8").splitlines())
            assert line_count <= 20, f"scripts/{script_name} has {line_count} lines (expected <= 20)"

    def test_req_011_03_script_shims_guard_nonexistent_src_in_sys_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-011-03]` All 7 `scripts/*.py` shims guard `_SRC` with `_SRC.is_dir()` (`<= 20` lines) so copied `scripts/` never pollute `sys.path`."""
        import runpy
        import shutil

        scripts_dir = REPO_ROOT / "scripts"
        expected_scripts = (
            "configure_env.py",
            "encrypt_secret.py",
            "evaluate.py",
            "prepare_dataset.py",
            "run_pipeline.py",
            "seed_db.py",
            "train.py",
        )

        isolated_ws = tmp_path / "isolated_no_src"
        copied_scripts_dir = isolated_ws / "scripts"
        copied_scripts_dir.mkdir(parents=True)
        nonexistent_src = str((isolated_ws / "src").resolve())

        for script_name in expected_scripts:
            src_script = scripts_dir / script_name
            src_text = src_script.read_text(encoding="utf-8")
            assert "if _SRC.is_dir() and str(_SRC) not in sys.path:" in src_text, (
                f"scripts/{script_name} missing `_SRC.is_dir()` guard"
            )
            assert len(src_text.splitlines()) <= 20

            dst_script = copied_scripts_dir / script_name
            shutil.copy2(src_script, dst_script)
            monkeypatch.setattr(sys, "path", [p for p in sys.path if p != nonexistent_src])
            ns = runpy.run_path(str(dst_script), run_name="shim_isolated_import")
            assert nonexistent_src not in sys.path, (
                f"Copied scripts/{script_name} injected nonexistent {nonexistent_src} into sys.path"
            )
            assert callable(ns.get("main")), f"scripts/{script_name} did not expose callable main()"

        # Positive check: when sibling src/ DOES exist and is absent from sys.path, shim prepends it
        ws_with_src = tmp_path / "ws_with_src"
        existing_src = (ws_with_src / "src").resolve()
        existing_src.mkdir(parents=True)
        (ws_with_src / "scripts").mkdir(parents=True)
        seed_copy = ws_with_src / "scripts" / "seed_db.py"
        shutil.copy2(scripts_dir / "seed_db.py", seed_copy)
        monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(existing_src)])
        runpy.run_path(str(seed_copy), run_name="shim_existing_src_import")
        assert sys.path[0] == str(existing_src)

        # Backward-compatible Python symbol re-exports in scripts/encrypt_secret.py (<= 20 lines)
        enc_ns = runpy.run_path(str(scripts_dir / "encrypt_secret.py"), run_name="shim_enc_reexport")
        for sym in ("encrypt_secret", "decrypt_secret", "SecretDecryptionError", "main"):
            assert sym in enc_ns, f"scripts/encrypt_secret.py missing backward-compatible export {sym!r}"

    def test_req_011_04_packaging_ml_extras_no_deps_free_and_dockerignore(self) -> None:
        """`[REQ-011-04]` `pyproject.toml` exposes `cva` script, isolates heavy ML deps in `[ml]`, drops `--no-deps`, and adds `.dockerignore`."""
        pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = pyproject_data["project"]
        scripts_map = project.get("scripts") or {}
        assert scripts_map.get("cva") == "video_analytics.cli:main"

        core_deps = " ".join(project.get("dependencies") or []).lower()
        for heavy_pkg in ("ultralytics", "scipy", "motmetrics"):
            assert heavy_pkg not in core_deps, f"{heavy_pkg} must move out of core dependencies"

        ml_deps = " ".join((project.get("optional-dependencies") or {}).get("ml") or []).lower()
        for heavy_pkg in ("ultralytics", "scipy", "motmetrics"):
            assert heavy_pkg in ml_deps, f"{heavy_pkg} must be declared in [project.optional-dependencies].ml"

        lock_text = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8").lower()
        for core_pkg in (
            "opencv-python==",
            "numpy==",
            "pyyaml==",
            "sqlalchemy==",
            "alembic==",
            "psycopg2-binary==",
            "flask==",
            "waitress==",
            "python-dotenv==",
            "cryptography==",
        ):
            assert core_pkg in lock_text, f"requirements.lock missing pinned core dependency {core_pkg!r}"

        for build_file in (
            REPO_ROOT / "Makefile",
            REPO_ROOT / "docker" / "Dockerfile.server",
            REPO_ROOT / ".github" / "workflows" / "ci.yml",
        ):
            text = build_file.read_text(encoding="utf-8")
            assert "--no-deps" not in text, f"Remove `--no-deps` hack from {build_file.name}"

        dockerignore = REPO_ROOT / ".dockerignore"
        assert dockerignore.is_file(), "Expected root .dockerignore"
        di_text = dockerignore.read_text(encoding="utf-8")
        for pattern in (
            ".env",
            ".env.*",
            ".git",
            ".venv",
            "data/",
            "**/__pycache__",
            "**/*.py[cod]",
            "**/*.egg-info",
            "**/*.pt",
        ):
            assert pattern in di_text, f"Missing recursive pattern {pattern!r} in .dockerignore"

        # Installed editable metadata in .venv must also isolate [ml] extras cleanly
        import importlib.metadata as im

        dists = [
            d
            for d in im.distributions()
            if (d.metadata.get("Name") or "").lower() == "campus-video-analytics-platform"
        ]
        assert len(dists) == 1, f"Expected single editable distribution metadata, found {len(dists)}"
        reqs = im.requires("campus-video-analytics-platform") or []
        for req_line in reqs:
            low = req_line.lower()
            for heavy_pkg in ("ultralytics", "scipy", "motmetrics"):
                if low.startswith(heavy_pkg):
                    assert "extra ==" in low and "ml" in low, (
                        f"Installed metadata still requires {heavy_pkg} unconditionally: {req_line!r}"
                    )

        # Missing [ml] extra (`ultralytics`) must raise actionable install guidance
        from video_analytics.common.config import load_model_config
        from video_analytics.detection.yolo_detector import YOLODetector
        import numpy as np

        det = YOLODetector(load_model_config(REPO_ROOT / "configs" / "model.yaml"))
        orig_ultra = sys.modules.get("ultralytics", ...)
        sys.modules["ultralytics"] = None  # type: ignore[assignment]
        try:
            with pytest.raises(ModuleNotFoundError, match=r"install-ml|\.\[ml\]"):
                det.detect(np.zeros((32, 32, 3), dtype=np.uint8))
        finally:
            if orig_ultra is ...:
                sys.modules.pop("ultralytics", None)
            else:
                sys.modules["ultralytics"] = orig_ultra  # type: ignore[assignment]

    def test_req_011_06_centralized_paths_and_runtime_lifecycle_override(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-011-06]` `common/paths.py` centralizes paths and UI routing updates persist to `data/runtime/lifecycle.override.yaml` without touching `configs/lifecycle.yaml`."""
        from video_analytics.common.config import (
            ConfigValidationError,
            load_lifecycle_config,
        )
        from video_analytics.common.paths import (
            ProjectPaths,
            get_repo_root,
            lifecycle_override_path,
            resolve_rel_path,
            to_repo_relative,
        )
        from video_analytics.dashboard import create_app

        assert get_repo_root() == REPO_ROOT.resolve()
        for bad_rel in ("", "   ", "/etc/passwd", "C:/Windows/win.ini", "../../outside.yaml"):
            with pytest.raises(ValueError):
                resolve_rel_path(bad_rel, repo_root=tmp_path)
        for bad_to_rel in ("", "   ", ".", "./.", tmp_path.parent / "outside.txt"):
            with pytest.raises(ValueError):
                to_repo_relative(bad_to_rel, repo_root=tmp_path)
        if sys.platform != "win32":
            outside_dir = tmp_path.parent / f"{tmp_path.name}_outside_sym"
            outside_dir.mkdir(exist_ok=True)
            sym = tmp_path / "escape_sym"
            sym.symlink_to(outside_dir)
            with pytest.raises(ValueError):
                to_repo_relative("escape_sym/secret.yaml", repo_root=tmp_path)
        ws = tmp_path / "ws"
        paths = ProjectPaths(ws)
        paths.configs_dir.mkdir(parents=True, exist_ok=True)
        for cfg_p in (REPO_ROOT / "configs").glob("*.yaml"):
            (paths.configs_dir / cfg_p.name).write_bytes(cfg_p.read_bytes())

        base_lc_bytes = paths.lifecycle_yaml.read_bytes()
        assert lifecycle_override_path(ws) == ws / "data" / "runtime" / "lifecycle.override.yaml"

        gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        assert "data/runtime/" in gitignore_text

        db_url = f"sqlite:///{(tmp_path / 'override_test.db').as_posix()}"
        app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
        try:
            container = app.extensions["service_container"]
            container.routing.update_model_routing(
                {
                    "pre_annotation_model": "yolov8n",
                    "training_base_scale": "yolov8m",
                    "native_fps": 30.0,
                }
            )
        finally:
            app.extensions["service_container"].shutdown()

        # Tracked configs/lifecycle.yaml MUST remain untouched byte-for-byte
        assert paths.lifecycle_yaml.read_bytes() == base_lc_bytes
        assert paths.lifecycle_override_yaml.is_file()

        reloaded = load_lifecycle_config(paths.lifecycle_yaml)
        assert reloaded.model_routing.pre_annotation_model == "yolov8n"
        assert reloaded.model_routing.training_base_scale == "yolov8m"
        assert reloaded.fps_profile.native_fps == 30.0

        # Non-positive FPS updates via UI service must fail closed BEFORE corrupting override YAML
        app_bad_fps = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
        try:
            with pytest.raises(ConfigValidationError, match="native_fps"):
                app_bad_fps.extensions["service_container"].routing.update_model_routing(
                    {"native_fps": 0.0}
                )
        finally:
            app_bad_fps.extensions["service_container"].shutdown()
        assert load_lifecycle_config(paths.lifecycle_yaml).fps_profile.native_fps == 30.0

        # Malicious/invalid override setting amp=True on Pascal baseline must still fail closed
        paths.lifecycle_override_yaml.write_text(
            "lifecycle:\n  training_augmentation:\n    amp: true\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="FP32"):
            load_lifecycle_config(paths.lifecycle_yaml)

    def test_req_011_06_dataset_repo_root_inference_and_cwd_independent_sqlite_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-011-06]` Dataset curation/weather helpers infer repo root without `parents[2]` assumptions, and `resolve_database_url` anchors fallback SQLite paths to repo root regardless of CWD."""
        import cv2
        import numpy as np
        from sqlalchemy.engine import make_url
        import yaml

        from video_analytics.common.paths import resolve_dataset_repo_root
        from video_analytics.dataset.curation import (
            freeze_dataset_version,
            ingest_yolo_export,
            profile_dataset,
        )
        from video_analytics.dataset.weather_augment import augment_train_split_all_weather
        import video_analytics.storage.session as session_mod

        # 1. Zero `.parents[` dataset-depth assumptions in dataset/curation.py and dataset/weather_augment.py
        for rel_mod in (
            "src/video_analytics/dataset/curation.py",
            "src/video_analytics/dataset/weather_augment.py",
        ):
            mod_text = (REPO_ROOT / rel_mod).read_text(encoding="utf-8")
            assert ".parents[" not in mod_text, f"Residual fixed-depth .parents[...] in {rel_mod}"

        # 2. Build synthetic 3-clip YOLOv8 export with distinct visual patterns (dHash > 4 across splits)
        export_dir = tmp_path / "synthetic_export"
        (export_dir / "train" / "images").mkdir(parents=True)
        (export_dir / "train" / "labels").mkdir(parents=True)
        (export_dir / "data.yaml").write_text(
            yaml.safe_dump({"names": ["person", "bicycle", "car", "motorcycle", "bus", "truck"]}),
            encoding="utf-8",
        )

        h, w = 96, 128
        img_a = np.zeros((h, w, 3), dtype=np.uint8)
        img_a[:, :, 0] = np.tile(np.linspace(10, 245, w, dtype=np.uint8), (h, 1))
        img_a[20:70, 30:90] = (40, 80, 200)

        img_b = np.zeros((h, w, 3), dtype=np.uint8)
        img_b[:, :, 1] = np.tile(np.linspace(245, 10, h, dtype=np.uint8)[:, None], (1, w))

        yy, xx = np.mgrid[0:h, 0:w]
        cb = (((xx // 16) + (yy // 16)) % 2 * 210 + 20).astype(np.uint8)
        img_c = np.stack([cb, 230 - cb, cb], axis=-1)

        for stem, frame, cls_id in (
            ("gateA_20220517_c01_f000001", img_a, 0),
            ("gateA_20220518_c02_f000001", img_b, 2),
            ("gateA_20220519_c03_f000001", img_c, 4),
        ):
            cv2.imwrite(str(export_dir / "train" / "images" / f"{stem}.jpg"), frame)
            (export_dir / "train" / "labels" / f"{stem}.txt").write_text(
                f"{cls_id} 0.500000 0.500000 0.250000 0.250000\n",
                encoding="utf-8",
            )

        # Workspace with configs/ marker: verify depth-1 (shallow) and depth-4 (deep) datasets with repo_root=None
        ws = tmp_path / "marked_ws"
        (ws / "configs").mkdir(parents=True)
        (ws / "configs" / "model.yaml").write_bytes((REPO_ROOT / "configs" / "model.yaml").read_bytes())

        shallow_ds = ws / "campus6_flat"
        deep_ds = ws / "data" / "projects" / "2026" / "campus6_deep"

        for ds_target, expected_rel in (
            (shallow_ds, "campus6_flat"),
            (deep_ds, "data/projects/2026/campus6_deep"),
        ):
            assert resolve_dataset_repo_root(ds_target) == ws.resolve()
            ing = ingest_yolo_export(export_dir, ds_target)  # repo_root omitted!
            assert ing["ingested_images"] == 3

            prof = profile_dataset(ds_target)  # repo_root omitted!
            assert prof["total_images"] == 3
            assert prof["total_boxes"] == 3

            frozen = freeze_dataset_version(ds_target)  # repo_root omitted!
            assert frozen["dataset_dir"] == expected_rel
            assert frozen["total_images"] == 3

            aug = augment_train_split_all_weather(
                ds_target, conditions=("night", "fog"), seed=42
            )  # repo_root omitted!
            assert aug["generated_images"] >= 2
            train_entries = [
                ln.strip()
                for ln in (ds_target / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert all(entry.startswith(f"{expected_rel}/images/") for entry in train_entries)

        # Bare `<ws>/data/datasets/<name>` test workspace without configs/.git/pyproject.toml (repo_root=None)
        bare_ws = tmp_path / "bare_ws"
        bare_ds = bare_ws / "data" / "datasets" / "campus6"
        assert resolve_dataset_repo_root(bare_ds) == bare_ws.resolve()
        ingest_yolo_export(export_dir, bare_ds)
        assert profile_dataset(bare_ds)["total_images"] == 3
        assert freeze_dataset_version(bare_ds)["dataset_dir"] == "data/datasets/campus6"
        assert augment_train_split_all_weather(bare_ds, conditions=("rain",))["generated_images"] >= 1

        # Nested `data/datasets/...` inside a marked workspace must prefer the workspace marker root
        nested_in_marked = ws / "experiments" / "run1" / "data" / "datasets" / "sub_ds"
        nested_in_marked.mkdir(parents=True)
        assert resolve_dataset_repo_root(nested_in_marked) == ws.resolve()

        # Dataset-self-relative YOLO layout (`path: .` and `splits/train.txt` containing `images/...`)
        self_rel_ds = tmp_path / "standalone_self_rel_ds"
        (self_rel_ds / "images").mkdir(parents=True)
        (self_rel_ds / "labels").mkdir(parents=True)
        (self_rel_ds / "splits").mkdir(parents=True)
        cv2.imwrite(str(self_rel_ds / "images" / "gateA_20220517_c01_f000001.jpg"), img_a)
        (self_rel_ds / "labels" / "gateA_20220517_c01_f000001.txt").write_text(
            "0 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8"
        )
        (self_rel_ds / "splits" / "train.txt").write_text(
            "images/gateA_20220517_c01_f000001.jpg\n", encoding="utf-8"
        )
        (self_rel_ds / "data.yaml").write_text(
            "path: .\ntrain: splits/train.txt\n"
            "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )
        assert resolve_dataset_repo_root(self_rel_ds) == self_rel_ds.resolve()
        assert profile_dataset(self_rel_ds)["total_images"] == 1
        assert freeze_dataset_version(self_rel_ds)["dataset_dir"] == "."
        assert (
            augment_train_split_all_weather(self_rel_ds, conditions=("night",))["generated_images"]
            == 1
        )

        # Symlinked dataset directory `<ws>/data/datasets/campus6 -> <ext_mount>/target`
        if sys.platform != "win32":
            ext_target = tmp_path / "ext_ssd_mount" / "campus6_storage"
            ext_target.mkdir(parents=True)
            sym_ws = tmp_path / "sym_ws"
            (sym_ws / "configs").mkdir(parents=True)
            (sym_ws / "configs" / "model.yaml").write_bytes(
                (REPO_ROOT / "configs" / "model.yaml").read_bytes()
            )
            (sym_ws / "data" / "datasets").mkdir(parents=True)
            sym_ds = sym_ws / "data" / "datasets" / "campus6"
            sym_ds.symlink_to(ext_target)

            assert resolve_dataset_repo_root(sym_ds) == sym_ws.resolve()
            ingest_yolo_export(export_dir, sym_ds, repo_root=sym_ws)
            assert profile_dataset(sym_ds)["total_images"] == 3
            assert freeze_dataset_version(sym_ds)["dataset_dir"] == "data/datasets/campus6"
            assert (
                augment_train_split_all_weather(sym_ds, conditions=("fog",))["generated_images"]
                >= 1
            )

        # 3. CWD-independent SQLite fallback resolution in storage/session.py
        unrelated_cwd = tmp_path / "unrelated_cwd"
        unrelated_cwd.mkdir()
        monkeypatch.chdir(unrelated_cwd)
        monkeypatch.delenv("DATABASE_URL", raising=False)

        fake_repo_cfg = tmp_path / "fake_repo_cfg"
        (fake_repo_cfg / "configs").mkdir(parents=True)
        (fake_repo_cfg / "configs" / "db.yaml").write_text(
            'database:\n  url: "${DATABASE_URL:-sqlite:///data/campus_monitoring_system.db}"\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(session_mod, "_repo_root", lambda: fake_repo_cfg)
        url_from_cfg = session_mod.resolve_database_url()
        assert (
            make_url(url_from_cfg).database
            == (fake_repo_cfg / "data" / "campus_monitoring_system.db").resolve().as_posix()
        )
        assert (fake_repo_cfg / "data").is_dir()
        assert not (unrelated_cwd / "data").exists(), "Must not create <cwd>/data on db.yaml fallback"

        fake_repo_default = tmp_path / "fake_repo_default"
        fake_repo_default.mkdir()
        monkeypatch.setattr(session_mod, "_repo_root", lambda: fake_repo_default)
        url_from_default = session_mod.resolve_database_url()
        assert (
            make_url(url_from_default).database
            == (fake_repo_default / "data" / "campus_monitoring_system.db").resolve().as_posix()
        )
        assert (fake_repo_default / "data").is_dir()
        assert not (unrelated_cwd / "data").exists(), "Must not create <cwd>/data on _DEFAULT_DB_URL fallback"

        # Repeated calls when .env defines relative sqlite:///data/... MUST remain idempotent & CWD-independent
        fake_repo_dotenv = tmp_path / "fake_repo_dotenv"
        fake_repo_dotenv.mkdir()
        (fake_repo_dotenv / ".env").write_text(
            "DATABASE_URL=sqlite:///data/campus_monitoring_system.db\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setattr(session_mod, "_repo_root", lambda: fake_repo_dotenv)
        dotenv_u1 = session_mod.resolve_database_url()
        dotenv_u2 = session_mod.resolve_database_url()
        expected_dotenv_db = (
            (fake_repo_dotenv / "data" / "campus_monitoring_system.db").resolve().as_posix()
        )
        assert make_url(dotenv_u1).database == expected_dotenv_db
        assert make_url(dotenv_u2).database == expected_dotenv_db
        assert not (unrelated_cwd / "data").exists(), (
            "Repeated resolve_database_url() with .env SQLite URL must never create <cwd>/data"
        )

        # Shell env with relative DATABASE_URL=sqlite:///data/... from subdirectory also anchors to repo_root
        monkeypatch.setenv("DATABASE_URL", "sqlite:///data/campus_monitoring_system.db")
        shell_rel_url = session_mod.resolve_database_url()
        assert make_url(shell_rel_url).database == expected_dotenv_db
        assert not (unrelated_cwd / "data").exists()
        monkeypatch.delenv("DATABASE_URL", raising=False)

        explicit_ws_cfg = tmp_path / "explicit_ws" / "configs" / "db.yaml"
        explicit_ws_cfg.parent.mkdir(parents=True)
        explicit_ws_cfg.write_text(
            'database:\n  url: "sqlite:///data/campus_monitoring_system.db"\n',
            encoding="utf-8",
        )
        (tmp_path / "explicit_ws" / ".env").write_text(
            "DATABASE_URL=sqlite:///data/ws_env.db\n",
            encoding="utf-8",
        )
        url_from_explicit_cfg = session_mod.resolve_database_url(db_config_path=explicit_ws_cfg)
        assert (
            make_url(url_from_explicit_cfg).database
            == (tmp_path / "explicit_ws" / "data" / "ws_env.db").resolve().as_posix()
        )
        assert "DATABASE_URL" not in __import__("os").environ, (
            "Explicit db_config_path lookup must not pollute global os.environ"
        )

        # Whitespace-only DATABASE_URL env var must also fall back cleanly to repo-anchored db.yaml default
        monkeypatch.setenv("DATABASE_URL", "   ")
        monkeypatch.setattr(session_mod, "_repo_root", lambda: fake_repo_cfg)
        url_ws_env = session_mod.resolve_database_url()
        assert (
            make_url(url_ws_env).database
            == (fake_repo_cfg / "data" / "campus_monitoring_system.db").resolve().as_posix()
        )
        assert not (unrelated_cwd / "data").exists()

    def test_req_011_07_env_0600_permissions_and_js_eschtml_single_quote(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-011-07]` `env_setup.write_env_file_securely` enforces `0600` POSIX permissions and all JS `escHtml` helpers escape `'`."""
        from configparser import ConfigParser
        from unittest.mock import patch
        from dotenv import dotenv_values
        from sqlalchemy.engine import make_url
        from video_analytics.common.env_setup import (
            main as configure_env_main,
            upsert_env_variable,
            write_env_file_securely,
        )

        env_target = tmp_path / ".env"
        env_target.write_text(
            "# header comment\nLOG_LEVEL=INFO\nexport DATABASE_URL = sqlite:///old.db\n",
            encoding="utf-8",
        )
        if sys.platform != "win32":
            env_target.chmod(0o644)

        upsert_env_variable(
            env_target,
            "DATABASE_URL",
            "postgresql+psycopg2://u:p@localhost:5432/db",
        )
        assert env_target.is_file()
        env_text = env_target.read_text(encoding="utf-8")
        assert "# header comment" in env_text
        assert "LOG_LEVEL=INFO" in env_text
        assert "sqlite:///old.db" not in env_text
        assert env_text.count("DATABASE_URL") == 1
        if sys.platform != "win32":
            mode = stat.S_IMODE(env_target.stat().st_mode)
            assert mode == 0o600, f"Expected 0600 permissions on .env, got {oct(mode)}"

        # Reject CR/LF header injection in env key or value
        with pytest.raises(ValueError):
            upsert_env_variable(env_target, "DATABASE_URL", "sqlite:///x.db\nCVA_ENV=development")

        # Interactive configure-env round-trip with spaces + @:/%# characters in password
        special_pw = "P@ss:w/rd%100 with spaces+1#!"
        prompts = iter(["127.0.0.1", "5432", "campus_monitoring_system", "cva_user"])
        with (
            patch("builtins.input", side_effect=lambda _p="": next(prompts)),
            patch("getpass.getpass", return_value=special_pw),
        ):
            assert configure_env_main(["--env-file", str(env_target)]) == 0

        saved_url = str(dotenv_values(env_target)["DATABASE_URL"])
        parsed_url = make_url(saved_url)
        assert parsed_url.username == "cva_user"
        assert parsed_url.password == special_pw
        cp = ConfigParser()
        cp.add_section("alembic")
        cp.set("alembic", "sqlalchemy.url", saved_url.replace("%", "%%"))
        assert cp.get("alembic", "sqlalchemy.url") == saved_url

        js_dir = REPO_ROOT / "src" / "video_analytics" / "dashboard" / "static" / "js"
        for js_name in ("annotator.js", "vault.js", "dashboard.js"):
            js_src = (js_dir / js_name).read_text(encoding="utf-8")
            assert "&#39;" in js_src, f"{js_name} escHtml must escape single quotes to &#39;"

    def test_req_011_10_diataxis_docs_mermaid_erd_and_zero_binary_images(self) -> None:
        """`[REQ-011-10]` Root governance docs, Diátaxis guides/reference/runbooks, Mermaid ERD, synced SQL, and zero broken links/images."""
        required_docs = (
            "README.md",
            "AGENTS.md",
            "CONTRIBUTING.md",
            "SECURITY.md",
            "CHANGELOG.md",
            "ARCHITECTURE.md",
            "docs/index.md",
            "docs/adr/0005-domain-first-clean-architecture-and-unified-cli.md",
            "docs/specs/011-clean-architecture-and-dx.md",
            "docs/how-to/local-setup-and-cli.md",
            "docs/how-to/dataset-cvat-and-training.md",
            "docs/reference/cli-and-api.md",
            "docs/reference/database-erd.md",
            "docs/reference/configuration.md",
            "docs/runbooks/deployment-and-operations.md",
            "docs/schema_seminar2.sql",
            "docs/schema_full_erd.sql",
        )
        for rel_doc in required_docs:
            p = REPO_ROOT / rel_doc
            assert p.is_file(), f"Missing required documentation file: {rel_doc}"

        agents_lines = len((REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines())
        assert agents_lines <= 100, f"AGENTS.md must stay <= 100 lines, got {agents_lines}"

        erd_text = (REPO_ROOT / "docs" / "reference" / "database-erd.md").read_text(encoding="utf-8")
        assert "```mermaid" in erd_text and "erDiagram" in erd_text
        for tbl in ("users", "pipeline_runs", "annotation_tasks", "training_jobs", "evaluation_runs"):
            assert tbl in erd_text
        assert "datasets |o--o{ model_versions" in erd_text
        assert "model_versions |o--o{ model_versions" in erd_text

        full_sql = (REPO_ROOT / "docs" / "schema_full_erd.sql").read_text(encoding="utf-8")
        for expected_sql_token in (
            "CREATE TABLE video_clips",
            "CREATE TABLE annotation_tasks",
            "CREATE TABLE training_jobs",
            "allow_tensor_core_amp",
            "ix_evaluation_runs_detector_model_id",
            "ix_model_versions_training_job_id",
        ):
            assert expected_sql_token in full_sql, (
                f"docs/schema_full_erd.sql out of sync; missing {expected_sql_token!r}"
            )

        # Zero .png/.jpg files inside docs/
        binary_imgs = [
            p.relative_to(REPO_ROOT).as_posix()
            for p in (REPO_ROOT / "docs").rglob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
        assert binary_imgs == [], f"Binary images forbidden in docs/: {binary_imgs}"

        # Validate relative Markdown file links across root & docs/
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        md_files = [
            *(REPO_ROOT.glob("*.md")),
            *((REPO_ROOT / "docs").rglob("*.md")),
        ]
        broken_links: list[str] = []
        for md_file in md_files:
            if md_file.name == "LOCAL_RUN_NOTE.md":
                continue
            content = md_file.read_text(encoding="utf-8")
            for raw_target in link_re.findall(content):
                target = raw_target.strip().split("#", 1)[0].strip()
                if (
                    not target
                    or target.startswith(("http://", "https://", "mailto:", "sidecar://"))
                ):
                    continue
                resolved = (md_file.parent / target).resolve()
                if not resolved.exists():
                    broken_links.append(
                        f"{md_file.relative_to(REPO_ROOT).as_posix()} -> {raw_target}"
                    )
        assert broken_links == [], f"Broken relative Markdown links: {broken_links}"
