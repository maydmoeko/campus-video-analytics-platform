"""Failing-first (`Red -> Green`) unit tests for `SPEC-010` (`[REQ-010-01]`, `[REQ-010-03]`, `[REQ-010-10]`)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestFlaskConfigAndServiceContainer:
    """Verify idiomatic Flask Config classes, zero `sys.path` mutation, and doc link parity."""

    def test_req_010_01_config_classes_cookie_and_proxyfix(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-010-01]` Config hierarchy resolves Dev/Test/Prod cleanly, isolates `cva_session`, and wires `ProxyFix`."""
        from werkzeug.middleware.proxy_fix import ProxyFix

        from video_analytics.dashboard import create_app
        from video_analytics.dashboard.config import (
            BaseConfig,
            DevelopmentConfig,
            ProductionConfig,
            TestingConfig,
            resolve_config_class,
        )

        assert issubclass(DevelopmentConfig, BaseConfig)
        assert issubclass(TestingConfig, BaseConfig)
        assert issubclass(ProductionConfig, BaseConfig)

        assert resolve_config_class("development") is DevelopmentConfig
        assert resolve_config_class("testing") is TestingConfig
        assert resolve_config_class("production") is ProductionConfig

        # Production mode without FLASK_SECRET_KEY must fail closed
        monkeypatch.setenv("CVA_ENV", "production")
        monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)
        with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
            create_app({"DATABASE_URL": f"sqlite:///{(tmp_path / 'prod_fail.db').as_posix()}"})

        # Testing/dev app with TRUSTED_PROXY_COUNT=1 wraps wsgi_app in ProxyFix & sets cva_session
        monkeypatch.setenv("CVA_ENV", "development")
        db_url = f"sqlite:///{(tmp_path / 'cfg_ok.db').as_posix()}"
        app = create_app(
            {
                "TESTING": True,
                "DATABASE_URL": db_url,
                "TRUSTED_PROXY_COUNT": 1,
            }
        )
        try:
            assert app.config["SESSION_COOKIE_NAME"] == "cva_session"
            assert app.config["PERMANENT_SESSION_LIFETIME"] == timedelta(hours=8)
            assert app.config["SESSION_COOKIE_HTTPONLY"] is True
            assert isinstance(app.wsgi_app, ProxyFix)
        finally:
            app.extensions["service_container"].shutdown()

    def test_req_010_03_service_container_zero_sys_path_mutation(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-010-03]` `ServiceContainer` composes typed domain services with zero `sys.path` script hacks."""
        from video_analytics.capture.timestamps import parse_recorded_timestamp
        from video_analytics.dashboard import create_app
        from video_analytics.dashboard.services.container import ServiceContainer
        from video_analytics.storage.seeding import seed_seminar2_defaults
        from video_analytics.training import (
            build_train_kwargs,
            compute_training_config_hash,
            resolve_git_commit,
        )

        assert callable(parse_recorded_timestamp)
        assert callable(seed_seminar2_defaults)
        assert callable(build_train_kwargs)
        assert callable(compute_training_config_hash)
        assert callable(resolve_git_commit)

        scripts_str = str(REPO_ROOT / "scripts")
        cleaned_path = [p for p in sys.path if Path(p).resolve() != (REPO_ROOT / "scripts").resolve()]
        orig_path = list(sys.path)
        sys.path[:] = cleaned_path
        try:
            db_url = f"sqlite:///{(tmp_path / 'container.db').as_posix()}"
            app = create_app({"TESTING": True, "DATABASE_URL": db_url})
            try:
                assert scripts_str not in sys.path
                container = app.extensions.get("service_container")
                assert isinstance(container, ServiceContainer)
                # Verify explicit composition of single-responsibility services
                for attr in (
                    "pipeline",
                    "monitor",
                    "training",
                    "routing",
                    "evaluation",
                    "sessions",
                    "datasets",
                    "cvat",
                    "admin",
                ):
                    assert hasattr(container, attr), f"Missing composed service {attr!r}"
                # Backward-compatible DashboardRuntime facade remains available without 10-way mixin MRO
                runtime = app.extensions["dashboard_runtime"]
                assert len(type(runtime).__mro__) <= 3
            finally:
                app.extensions["service_container"].shutdown()
        finally:
            sys.path[:] = orig_path

    def test_req_010_10_docs_links_valid_and_adr_0004_present(self) -> None:
        """`[REQ-010-10]` Zero hardcoded `file:///D:/` Windows links in `docs/specs/` and `ADR-0004` exists."""
        for spec_file in sorted((REPO_ROOT / "docs" / "specs").glob("*.md")):
            content = spec_file.read_text(encoding="utf-8")
            assert "file:///D:/" not in content and "file:///d:/" not in content, (
                f"Broken hardcoded Windows path remained in {spec_file.name}"
            )

        adr_files = list((REPO_ROOT / "docs" / "adr").glob("0004-*.md"))
        assert len(adr_files) == 1
        adr_text = adr_files[0].read_text(encoding="utf-8")
        assert "Blueprint" in adr_text and "ServiceContainer" in adr_text
