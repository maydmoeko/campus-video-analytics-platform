"""Phase 1 P1 Security Hardening & CPU CVAT Compose verification (`[REQ-SEC-01]..[REQ-SEC-05]`).

Verifies Red -> Green negative security controls against:
- `[REQ-SEC-01]`: Backslash / control-char / encoded open-redirect hardening (`_safe_next_url` + `/login`)
- `[REQ-SEC-02]`: Zero `--database-url` exposure in child training subprocess CLI argv (`env["DATABASE_URL"]` only)
- `[REQ-SEC-03]`: SSRF DNS resolution via `socket.getaddrinfo` (`.nip.io` & unresolved hosts) + env-variable camera allowlists
- `[REQ-SEC-04]`: `FLASK_SECRET_KEY` production fail-fast, `SESSION_COOKIE_SECURE`, and IP-scoped brute-force throttling without cross-IP admin lockout
- `[REQ-SEC-05]`: Complete CPU-only CVAT v2.16.1 `docker/docker-compose.yml` service topology & variable-driven `.env.example`
"""

from __future__ import annotations

import ipaddress
from pathlib import Path
import re
import shutil
import socket
import sys
from unittest.mock import MagicMock

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from seed_db import seed_seminar2_defaults  # noqa: E402
from video_analytics.capture.video_source import parse_capture_target  # noqa: E402
from video_analytics.common.config import ConfigValidationError  # noqa: E402
from video_analytics.dashboard.app import create_app  # noqa: E402
from video_analytics.dashboard.auth import ensure_user  # noqa: E402
from video_analytics.dashboard.routes.views import _safe_next_url  # noqa: E402
from video_analytics.storage.models import Base  # noqa: E402
from video_analytics.storage.repository import AnalyticsRepository  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

_CSRF_RE = re.compile(r'<input[^>]*name="csrf_token"[^>]*value="([^"]+)"')


def _setup_app(tmp_path: Path, *, testing: bool = True):
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    (ws / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
    (ws / "data" / "datasets" / "campus6").mkdir(parents=True, exist_ok=True)
    (ws / "data" / "datasets" / "campus6" / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: images\nval: images\nnames: ['person','bicycle','car','motorcycle','bus','truck']\n",
        encoding="utf-8",
    )
    (ws / "models" / "weights").mkdir(parents=True, exist_ok=True)

    db_url = f"sqlite:///{(tmp_path / 'sec_p1.db').as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    factory = build_session_factory(engine)
    with session_scope(factory) as session:
        seed_seminar2_defaults(
            session,
            model_config_path=ws / "configs" / "model.yaml",
            tracking_config_path=ws / "configs" / "tracking.yaml",
            counting_lines_config_path=ws / "configs" / "counting_lines.yaml",
        )
        ensure_user(
            session,
            username="sec_admin",
            email="sec_admin@ucsy.edu.mm",
            password_plaintext="SecAdminPass!23",
            role_name="Admin",
        )
        repo = AnalyticsRepository(session)
        ds = repo.create_dataset(
            name="campus6",
            version="v-sec",
            data_yaml_path="data/datasets/campus6/data.yaml",
        )
        repo.freeze_dataset(ds.dataset_id, manifest_sha256="d" * 64)
        ds_id = int(ds.dataset_id)

    app = create_app({"TESTING": testing, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
    return app, ws, db_url, engine, factory, ds_id


class TestP1SecurityHardening:
    def test_req_sec_01_open_redirect_backslash_and_control_char_blocked(self, tmp_path: Path) -> None:
        """`[REQ-SEC-01]` Reject `/\\evil.example`, `\\\\evil.example`, control chars, and encoded slashes."""
        app, _ws, _db_url, engine, _factory, _ds_id = _setup_app(tmp_path)
        try:
            with app.test_request_context("/login"):
                for payload in (
                    r"/\evil.example",
                    r"/\evil.example/path",
                    r"\\evil.example",
                    "///evil.example",
                    "/%5cevil.example",
                    "/%5Cevil.example",
                    "\t/reports",
                    "/reports\r\nLocation: https://evil.example",
                    "https://evil.example/login",
                ):
                    assert _safe_next_url(payload) == "/", f"Bypassed _safe_next_url with {payload!r}"

                assert _safe_next_url("/reports?tab=daily") == "/reports?tab=daily"

            client = app.test_client()
            csrf = _CSRF_RE.search(client.get("/login").get_data(as_text=True)).group(1)
            resp = client.post(
                "/login",
                data={
                    "username": "sec_admin",
                    "password": "SecAdminPass!23",
                    "csrf_token": csrf,
                    "next": r"/\evil.example",
                },
                follow_redirects=False,
            )
            assert resp.status_code == 302
            assert resp.headers["Location"].endswith("/")
            assert "evil.example" not in resp.headers["Location"]
        finally:
            app.extensions["dashboard_runtime"].shutdown()
            engine.dispose()

    def test_req_sec_02_training_subprocess_passes_database_url_via_env_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-SEC-02]` Child training `subprocess.Popen` must receive `DATABASE_URL` in env, never in argv."""
        app, _ws, db_url, engine, _factory, ds_id = _setup_app(tmp_path)
        try:
            runtime = app.extensions["dashboard_runtime"]
            captured: dict[str, object] = {}

            fake_proc = MagicMock()
            fake_proc.pid = 42424
            fake_proc.poll.return_value = 0
            fake_proc.wait.return_value = 0
            fake_proc.communicate.return_value = ("", None)
            fake_proc.returncode = 0
            fake_proc.stdout = None

            def _fake_popen(cmd, **kwargs):
                captured["cmd"] = list(cmd)
                captured["env"] = dict(kwargs.get("env") or {})
                return fake_proc

            import video_analytics.dashboard.services as services_mod

            monkeypatch.setattr(services_mod.subprocess, "Popen", _fake_popen)
            acquired, info = runtime.trigger_training(
                scale="yolov8n",
                dataset_id=ds_id,
                epochs=1,
                dry_run=True,
                synchronous=False,
            )
            assert acquired is True
            assert info["status"] == "started"

            cmd = captured["cmd"]
            env = captured["env"]
            assert "--database-url" not in cmd
            assert all(db_url not in str(arg) for arg in cmd)
            assert env["DATABASE_URL"] == db_url
            if runtime._training_thread is not None:
                runtime._training_thread.join(timeout=2.0)
        finally:
            runtime = app.extensions["dashboard_runtime"]
            runtime._training_proc = None
            if runtime.training_lock.locked():
                runtime.training_lock.release()
            runtime.shutdown()
            engine.dispose()

    def test_req_sec_03_ssrf_dns_resolution_and_env_camera_allowlist(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-SEC-03]` Resolve hostnames via `getaddrinfo`, block rebinding IPs, and support env CIDR/host variables."""
        repo = tmp_path / "repo"
        repo.mkdir(parents=True, exist_ok=True)

        # 1. Hostname resolving to cloud link-local metadata (e.g. 169.254.169.254.nip.io) MUST fail closed
        def _dns_metadata(host, *_args, **_kwargs):
            if host == "169.254.169.254.nip.io":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))]
            if host == "cam-lan.ucsy.local":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.50.12", 554))]
            raise socket.gaierror("unresolved in offline test")

        monkeypatch.setattr(socket, "getaddrinfo", _dns_metadata)

        with pytest.raises(ConfigValidationError, match="link-local|blocked|metadata"):
            parse_capture_target("http://169.254.169.254.nip.io/latest/meta-data/", repo_root=repo)

        with pytest.raises(ConfigValidationError, match="link-local|blocked|metadata"):
            parse_capture_target("rtsp://169.254.169.254.nip.io:554/stream", repo_root=repo)

        # 2. Unresolvable arbitrary hostname MUST fail closed
        with pytest.raises(ConfigValidationError, match="resolve|blocked|allow"):
            parse_capture_target("http://unresolvable-external.invalid/video", repo_root=repo)

        # 3. Variable-driven camera allowlist & URI env expansion (no hardcoded campus IPs in source)
        monkeypatch.setenv("CAMERA_ALLOWED_CIDRS", "192.168.50.0/24")
        monkeypatch.setenv("CAMERA_RTSP_HOST", "cam-lan.ucsy.local")
        monkeypatch.delenv("CAMERA_ALLOWED_HOSTS", raising=False)

        ok_lan = parse_capture_target("rtsp://${CAMERA_RTSP_HOST}:554/stream", repo_root=repo)
        assert ok_lan.kind == "rtsp"
        assert ok_lan.source_uri == "rtsp://cam-lan.ucsy.local:554/stream"

        with pytest.raises(ConfigValidationError, match="CAMERA_ALLOWED|allow"):
            parse_capture_target("http://10.99.99.99:8080/video", repo_root=repo)

        with pytest.raises(ConfigValidationError, match="CAMERA_ALLOWED|allow"):
            parse_capture_target("http://192.168.1.42:8080/video", repo_root=repo)

    def test_req_sec_04_prod_secret_fail_fast_cookie_secure_and_ip_scoped_lockout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-SEC-04]` Fail fast on missing prod `FLASK_SECRET_KEY`, set `SESSION_COOKIE_SECURE`, and isolate lockout by IP."""
        ws = tmp_path / "ws"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        (ws / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
        db_url = f"sqlite:///{(tmp_path / 'sec_prod.db').as_posix()}"

        # 1. Production mode without FLASK_SECRET_KEY must raise RuntimeError
        monkeypatch.setenv("CVA_ENV", "production")
        monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)
        with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
            create_app({"TESTING": False, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})

        # Placeholder CHANGE_ME_* must also fail fast in production
        monkeypatch.setenv("FLASK_SECRET_KEY", "CHANGE_ME_REPLACE_WITH_RANDOM_64_HEX_CHARS")
        with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
            create_app({"TESTING": False, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})

        # 2. Valid production key enables SESSION_COOKIE_SECURE by default
        monkeypatch.setenv("FLASK_SECRET_KEY", "a" * 64)
        engine = build_engine(db_url)
        Base.metadata.create_all(engine)
        factory = build_session_factory(engine)
        with session_scope(factory) as session:
            seed_seminar2_defaults(
                session,
                model_config_path=ws / "configs" / "model.yaml",
                tracking_config_path=ws / "configs" / "tracking.yaml",
                counting_lines_config_path=ws / "configs" / "counting_lines.yaml",
            )
            ensure_user(
                session,
                username="campus_admin",
                email="campus_admin@ucsy.edu.mm",
                password_plaintext="CampusPass!99",
                role_name="Admin",
            )
        engine.dispose()

        prod_app = create_app({"TESTING": False, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
        try:
            assert prod_app.config["SESSION_COOKIE_SECURE"] is True
            assert prod_app.config["SESSION_COOKIE_HTTPONLY"] is True

            # 3. IP-scoped brute-force lockout: attacker IP cannot DoS legitimate admin from campus IP
            monkeypatch.delenv("CVA_ENV", raising=False)
            dev_app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
            try:
                attacker = dev_app.test_client()
                a_csrf = _CSRF_RE.search(attacker.get("/login").get_data(as_text=True)).group(1)
                for _ in range(5):
                    attacker.post(
                        "/login",
                        data={
                            "username": "campus_admin",
                            "password": "WrongPassword!",
                            "csrf_token": a_csrf,
                        },
                        environ_base={"REMOTE_ADDR": "203.0.113.50"},
                    )
                blocked = attacker.post(
                    "/login",
                    data={
                        "username": "campus_admin",
                        "password": "CampusPass!99",
                        "csrf_token": a_csrf,
                    },
                    environ_base={"REMOTE_ADDR": "203.0.113.50"},
                )
                assert blocked.status_code == 429

                # Legitimate admin from separate campus workstation IP succeeds!
                legit = dev_app.test_client()
                l_csrf = _CSRF_RE.search(legit.get("/login").get_data(as_text=True)).group(1)
                ok = legit.post(
                    "/login",
                    data={
                        "username": "campus_admin",
                        "password": "CampusPass!99",
                        "csrf_token": l_csrf,
                    },
                    environ_base={"REMOTE_ADDR": "198.51.100.12"},
                    follow_redirects=False,
                )
                assert ok.status_code == 302
            finally:
                dev_app.extensions["dashboard_runtime"].shutdown()
        finally:
            prod_app.extensions["dashboard_runtime"].shutdown()

    def test_req_sec_05_complete_cpu_cvat_compose_and_variable_env_example(self) -> None:
        """`[REQ-SEC-05]` CVAT compose includes UI/OPA/Traefik/workers without GPU and `.env.example` avoids hardcoded IPs."""
        compose_path = REPO_ROOT / "docker" / "docker-compose.yml"
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        services = compose["services"]

        expected_services = {
            "cvat_db",
            "cvat_redis_inmem",
            "cvat_redis_ondisk",
            "traefik",
            "cvat_opa",
            "cvat_server",
            "cvat_ui",
            "cvat_worker_import",
            "cvat_worker_export",
            "cvat_worker_annotation",
            "cvat_worker_utils",
        }
        assert expected_services.issubset(set(services.keys()))

        # Must run CPU-only with no Nuclio GPU serverless container
        assert not any("nuclio" in name.lower() for name in services)
        assert services["cvat_server"]["environment"]["CUDA_VISIBLE_DEVICES"] == ""
        assert services["traefik"]["ports"] == ["127.0.0.1:8080:8080"]

        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        assert "CAMERA_ALLOWED_HOSTS" in env_example
        assert "CAMERA_ALLOWED_CIDRS" in env_example
        assert "SESSION_COOKIE_SECURE" in env_example
        assert "192.168." not in env_example
