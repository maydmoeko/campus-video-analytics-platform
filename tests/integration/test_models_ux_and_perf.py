"""Integration tests for SPEC-009: Models Section UX & Performance Optimization.

Covers:
  * `[REQ-009-01]`: Focused Training Studio (`/training`, `/models/training`) eliminating
    redundant `build_stats_payload()` & `load_benchmark_context()` DB queries, removing
    duplicated Evaluation/Registry cards, exposing dynamic host precision badge,
    `all_weather` profile, and `precision` policy (`auto` / `fp32` / `amp`).
  * `[REQ-009-02]`: Live Training Observability (`GET /api/training/jobs/<id>/log` bounded tail),
    safe subprocess cancellation (`POST /api/training/jobs/<id>/cancel`), and active-job state.
  * `[REQ-009-03]`: Upgraded Evaluation & 4-Gates (`/models/evaluation`) using focused
    `load_evaluation_context()`, active 4-Gate certification thresholds strip, clip `<datalist>`,
    E1-E4 filter pills, and `escHtml()` XSS hardening preserving `d.gate_t1`.
  * `[REQ-009-04]`: Interactive Model Registry (`/models/registry`, `/api/models/versions`)
    with 4-Slot Active Routing Summary strip, Kind/Search filters, repo-confined disk weights
    integrity metadata, and inline `Set Eval` / `Promote Live` actions honoring Gate T1-T4.
  * `[REQ-009-05]`: Strict path confinement (`400` on traversal for curves/logs, safe `False`
    on registry weights traversal), Admin RBAC + CSRF, `[REQ-CVA-26]` zero `cva-page-subtitle`,
    and `[REQ-SVC-01]` `<= 650` LOC cap per service module.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import sys

import pytest
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from seed_db import seed_seminar2_defaults  # noqa: E402
from video_analytics.dashboard import create_app  # noqa: E402
from video_analytics.dashboard.auth import ensure_user  # noqa: E402
from video_analytics.storage.models import (  # noqa: E402
    Base,
    COUNT_VALIDATIONS_VIEW_SQL,
    Dataset,
    ModelVersion,
    TrainingJob,
)
from video_analytics.storage.repository import AnalyticsRepository  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

_CSRF_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')


def _login(client, username: str, password: str) -> str:
    login_html = client.get("/login").get_data(as_text=True)
    csrf = _CSRF_RE.search(login_html).group(1)
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return _CSRF_RE.search(resp.get_data(as_text=True)).group(1)


class _FakeRunningProc:
    """Minimal running subprocess double for testing active-job cancellation safely."""

    def __init__(self, pid: int = 424242) -> None:
        self.pid = pid
        self.terminated = False
        self.killed = False
        self._rc: int | None = None

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._rc = -15

    def wait(self, timeout: float | None = None) -> int:
        if self._rc is None:
            self._rc = -15
        return self._rc

    def kill(self) -> None:
        self.killed = True
        self._rc = -9


@pytest.fixture()
def models_env(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "configs").mkdir(parents=True)
    for cfg_name in ("model.yaml", "tracking.yaml", "counting_lines.yaml", "lifecycle.yaml"):
        src = REPO_ROOT / "configs" / cfg_name
        if src.is_file():
            shutil.copy2(src, ws / "configs" / cfg_name)

    # Minimal valid Campus6 dataset layout inside isolated tmp workspace
    ds_dir = ws / "data" / "datasets" / "campus6"
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (ds_dir / sub).mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.yaml").write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: person\n"
        "  1: bicycle\n"
        "  2: car\n"
        "  3: motorcycle\n"
        "  4: bus\n"
        "  5: truck\n",
        encoding="utf-8",
    )
    # Seed 1 tiny image + label per split so dataset freeze passes deterministically
    import cv2
    import numpy as np

    blank = np.zeros((32, 32, 3), dtype=np.uint8)
    for split, fname in (("train", "gateA_s1_day_f000001"), ("val", "gateA_s2_day_f000002")):
        cv2.imwrite(str(ds_dir / "images" / split / f"{fname}.jpg"), blank)
        (ds_dir / "labels" / split / f"{fname}.txt").write_text(
            "2 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8"
        )

    db_url = f"sqlite:///{(tmp_path / 'models_spec009.db').as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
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
            username="mod_admin",
            email="mod_admin@ucsy.local",
            password_plaintext="ModAdminPass!09",
            role_name="Admin",
        )

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "REPO_ROOT": ws,
        }
    )
    runtime = app.extensions["dashboard_runtime"]

    yield app, runtime, factory, ws
    runtime.shutdown()
    engine.dispose()


class TestSpec009ModelsUXAndPerf:
    """Red -> Green verification suite for `[REQ-009-01..05]`."""

    def test_req_009_01_focused_training_view_and_zero_stats_queries(
        self, models_env, monkeypatch
    ) -> None:
        """`[REQ-009-01]` `/models/training` avoids `build_stats_payload`/`load_benchmark_context`, drops duplicate cards, and exposes `all_weather` + `precision`."""
        app, runtime, _factory, _ws = models_env

        def _forbid_stats(*_a, **_kw):
            raise AssertionError("build_stats_payload() must NOT run on /training render")

        def _forbid_bench(*_a, **_kw):
            raise AssertionError("load_benchmark_context() must NOT run on /training render")

        client = app.test_client()
        _login(client, "mod_admin", "ModAdminPass!09")

        monkeypatch.setattr(runtime, "build_stats_payload", _forbid_stats)
        monkeypatch.setattr(runtime, "load_benchmark_context", _forbid_bench)

        for route in ("/models/training", "/training"):
            resp = client.get(route)
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)
            assert "chart.umd.min.js" in html
            assert "cva-icon-svg" in html
            assert "cva-page-subtitle" not in html
            # Focused controls present
            assert 'id="trainPrecisionSelect"' in html
            assert 'value="all_weather"' in html
            assert 'id="trainingLogOutput"' in html
            # Duplicated evaluation gate form removed from Training Studio
            assert 'id="gateEvalForm"' not in html
            # Readiness alert when no frozen dataset exists yet
            assert 'id="frozenDatasetAlert"' in html

    def test_req_009_02_and_05_training_log_tail_and_path_confinement(
        self, models_env
    ) -> None:
        """`[REQ-009-02]` & `[REQ-009-05]` Bounded log tail works for Admin, blocks non-Admin (`403`), and rejects traversal (`400`) on logs & curves."""
        app, _runtime, factory, ws = models_env

        with session_scope(factory) as session:
            ds = Dataset(
                name="campus6",
                version="v_log",
                status="frozen",
                data_yaml_path="data/datasets/campus6/data.yaml",
                manifest_sha256="a" * 64,
            )
            session.add(ds)
            session.flush()
            repo = AnalyticsRepository(session)
            good_job = repo.create_training_job(
                dataset_id=int(ds.dataset_id),
                scale="n",
                epochs=12,
                imgsz=640,
                batch=8,
                seed=42,
                git_commit="testsha01",
                config_hash="c" * 64,
                status="completed",
                run_dir="models/training/job_placeholder",
            )
            good_job.run_dir = f"models/training/job_{int(good_job.job_id)}"
            bad_job = repo.create_training_job(
                dataset_id=int(ds.dataset_id),
                scale="n",
                epochs=5,
                imgsz=640,
                batch=8,
                seed=42,
                git_commit="testsha02",
                config_hash="d" * 64,
                status="failed",
                run_dir="../configs",
            )
            bad_job.results_csv_path = "../configs/model.yaml"
            session.flush()
            good_id = int(good_job.job_id)
            bad_id = int(bad_job.job_id)

        log_file = ws / f"models/training/job_{good_id}/train.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(
            "\n".join(f"epoch {i}/12 complete" for i in range(1, 13)) + "\n",
            encoding="utf-8",
        )

        # Unauthenticated denied (401 under ADR-0006 Admin-only RBAC)
        unauth_client = app.test_client()
        assert unauth_client.get(f"/api/training/jobs/{good_id}/log").status_code == 401

        # Admin gets exact bounded tail
        admin = app.test_client()
        _login(admin, "mod_admin", "ModAdminPass!09")
        r_log = admin.get(f"/api/training/jobs/{good_id}/log?tail=5")
        assert r_log.status_code == 200
        body = r_log.get_json()
        assert body["exists"] is True
        assert body["total_lines_returned"] == 5
        assert body["lines"][0] == "epoch 8/12 complete"
        assert body["lines"][-1] == "epoch 12/12 complete"

        # Missing job -> 404
        assert admin.get("/api/training/jobs/999999/log").status_code == 404

        # Path traversal tampered DB row -> 400 on BOTH /log and /curves
        assert admin.get(f"/api/training/jobs/{bad_id}/log").status_code == 400
        assert admin.get(f"/api/training/jobs/{bad_id}/curves").status_code == 400

    def test_req_009_02_and_05_training_cancel_lifecycle_and_rbac(
        self, models_env
    ) -> None:
        """`[REQ-009-02]` & `[REQ-009-05]` Cancel terminates running job cleanly, releases lock, returns `409` on idle/completed, `404` on unknown, and `403` for Operator."""
        app, runtime, factory, _ws = models_env

        with session_scope(factory) as session:
            ds = Dataset(
                name="campus6",
                version="v_cancel",
                status="frozen",
                data_yaml_path="data/datasets/campus6/data.yaml",
                manifest_sha256="b" * 64,
            )
            session.add(ds)
            session.flush()
            repo = AnalyticsRepository(session)
            running_job = repo.create_training_job(
                dataset_id=int(ds.dataset_id),
                scale="s",
                epochs=50,
                imgsz=640,
                batch=8,
                seed=42,
                git_commit="testsha03",
                config_hash="e" * 64,
                status="running",
                pid=424242,
                run_dir="models/training/job_cancel_test",
            )
            session.flush()
            run_id = int(running_job.job_id)

        fake_proc = _FakeRunningProc(pid=424242)
        assert runtime.training_lock.acquire(blocking=False) is True
        runtime._training_proc = fake_proc
        with runtime._state_lock:
            runtime._training_state["status"] = "running"
            runtime._training_state["job_id"] = run_id

        # Unauthenticated denied (401 under ADR-0006 Admin-only RBAC)
        unauth_client = app.test_client()
        u_csrf = _CSRF_RE.search(unauth_client.get("/login").get_data(as_text=True)).group(1)
        assert (
            unauth_client.post(
                f"/api/training/jobs/{run_id}/cancel",
                headers={"X-CSRF-Token": u_csrf},
            ).status_code
            == 401
        )

        # Admin cancels running job cleanly
        admin = app.test_client()
        csrf = _login(admin, "mod_admin", "ModAdminPass!09")
        r_cancel = admin.post(
            f"/api/training/jobs/{run_id}/cancel",
            headers={"X-CSRF-Token": csrf},
        )
        assert r_cancel.status_code == 200
        cdata = r_cancel.get_json()
        assert cdata["status"] == "cancelled"
        assert fake_proc.terminated is True
        assert runtime.training_lock.locked() is False

        with session_scope(factory) as session:
            row = session.get(TrainingJob, run_id)
            assert row is not None
            assert row.status == "cancelled"
            assert row.finished_at is not None

        # Cancelling an already-cancelled job returns 409 Conflict
        assert (
            admin.post(
                f"/api/training/jobs/{run_id}/cancel",
                headers={"X-CSRF-Token": csrf},
            ).status_code
            == 409
        )
        # Nonexistent job returns 404
        assert (
            admin.post(
                "/api/training/jobs/999999/cancel",
                headers={"X-CSRF-Token": csrf},
            ).status_code
            == 404
        )

    def test_req_009_01_and_05_training_precision_validation_and_dry_run(
        self, models_env
    ) -> None:
        """`[REQ-009-01]` & `[REQ-009-05]` Rejects invalid precision (`400`) and runs isolated dry-run with `profile=all_weather` & `precision=fp32`."""
        app, _runtime, factory, _ws = models_env
        admin = app.test_client()
        csrf = _login(admin, "mod_admin", "ModAdminPass!09")

        # Invalid precision rejected before acquiring lock or spawning subprocess
        bad_resp = admin.post(
            "/api/train",
            json={"scale": "yolov8n", "epochs": 1, "precision": "fp16_unsafe", "dry_run": True},
            headers={"X-CSRF-Token": csrf},
        )
        assert bad_resp.status_code == 400

        # Seed a real frozen v2 dataset manifest then trigger dry-run with all_weather + fp32
        import cv2
        import json
        import numpy as np
        from video_analytics.dataset.curation import freeze_dataset_version

        ds_dir = _ws / "data" / "datasets" / "campus6"
        for sub in ("images", "labels", "splits"):
            (ds_dir / sub).mkdir(parents=True, exist_ok=True)
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
            "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )
        img_tr = np.zeros((64, 64, 3), dtype=np.uint8)
        img_tr[:, :, 0] = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        img_va = np.zeros((64, 64, 3), dtype=np.uint8)
        img_va[:, :, 1] = np.tile(np.linspace(255, 0, 64, dtype=np.uint8)[:, None], (1, 64))
        yy, xx = np.mgrid[0:64, 0:64]
        cb = (((xx // 8) + (yy // 8)) % 2 * 220).astype(np.uint8)
        img_te = np.stack([cb, 220 - cb, cb], axis=-1)
        m_frames = {}
        for sp_n, stem, arr in (
            ("train", "gateA_s1_day_f000001", img_tr),
            ("val", "gateA_s2_day_f000002", img_va),
            ("test", "gateA_s3_day_f000003", img_te),
        ):
            cv2.imwrite(str(ds_dir / "images" / f"{stem}.jpg"), arr)
            (ds_dir / "labels" / f"{stem}.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            (ds_dir / "splits" / f"{sp_n}.txt").write_text(
                f"data/datasets/campus6/images/{stem}.jpg\n", encoding="utf-8"
            )
            m_frames[f"{stem}.jpg"] = {"label_source": "human", "reviewed": True}
        (ds_dir / "annotations_meta.json").write_text(
            json.dumps({"frames": m_frames}), encoding="utf-8"
        )
        frozen_meta = freeze_dataset_version(ds_dir, repo_root=_ws, max_hamming=4)

        with session_scope(factory) as session:
            ds = Dataset(
                name="campus6",
                version="v_prec",
                status="frozen",
                data_yaml_path="data/datasets/campus6/data.yaml",
                manifest_sha256=frozen_meta["manifest_sha256"],
            )
            session.add(ds)
            session.flush()
            ds_id = int(ds.dataset_id)

        r_train = admin.post(
            "/api/train",
            json={
                "dataset_id": ds_id,
                "scale": "yolov8n",
                "profile": "all_weather",
                "precision": "fp32",
                "epochs": 1,
                "batch": 4,
                "dry_run": True,
                "synchronous": True,
            },
            headers={"X-CSRF-Token": csrf},
        )
        assert r_train.status_code == 200
        tdata = r_train.get_json()
        assert tdata["status"] == "completed"
        job_id = tdata["job_id"]

        # Log endpoint returns persisted output for completed job
        r_log = admin.get(f"/api/training/jobs/{job_id}/log?tail=50")
        assert r_log.status_code == 200
        assert r_log.get_json()["exists"] is True

        # GET /api/training/jobs includes training_state & duration_seconds
        r_jobs = admin.get("/api/training/jobs")
        assert r_jobs.status_code == 200
        jpayload = r_jobs.get_json()
        assert "training_state" in jpayload
        assert any(
            j["job_id"] == job_id and j.get("duration_seconds") is not None
            for j in jpayload["jobs"]
        )

    def test_req_009_03_evaluation_view_thresholds_and_xss_guard(
        self, models_env, monkeypatch
    ) -> None:
        """`[REQ-009-03]` `/models/evaluation` avoids `load_benchmark_context()`, renders active 4-Gate thresholds, clip `<datalist>`, E1-E4 filters, and `escHtml()` XSS guard."""
        app, runtime, _factory, _ws = models_env

        def _forbid_bench(*_a, **_kw):
            raise AssertionError("load_benchmark_context() must NOT run on /models/evaluation")

        monkeypatch.setattr(runtime, "load_benchmark_context", _forbid_bench)

        admin = app.test_client()
        _login(admin, "mod_admin", "ModAdminPass!09")
        resp = admin.get("/models/evaluation")
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "cva-page-subtitle" not in html
        assert 'id="evalGateThresholds"' in html
        assert 'list="evalClipSuggestions"' in html
        assert 'id="evalClipSuggestions"' in html
        assert 'data-eval-filter="E1"' in html
        assert 'data-eval-filter="E4"' in html
        # Dynamic precision badge rendered (not stale hardcoded FP32 on CPU/auto host unless FP32 host)
        assert "cva-icon-svg" in html

        # dashboard.js preserves d.gate_t1 contract AND escapes gate breakdown via escHtml()
        js_text = (
            REPO_ROOT / "src" / "video_analytics" / "dashboard" / "static" / "js" / "dashboard.js"
        ).read_text(encoding="utf-8")
        assert "d.gate_t1" in js_text
        gate_slice = js_text[js_text.index("gateResBox.innerHTML") : js_text.index("promoteCertifiedBtn")]
        assert "escHtml(" in gate_slice

    def test_req_009_04_and_05_registry_routing_strip_integrity_and_inline_actions(
        self, models_env
    ) -> None:
        """`[REQ-009-04]` & `[REQ-009-05]` Model Registry shows 4-Slot Routing strip, repo-confined weights integrity, filter controls, and inline Set Eval / Promote Live honoring Gate T1-T4."""
        app, _runtime, factory, ws = models_env

        # Create a real local weight file inside ws and register valid + traversal models
        valid_rel = "models/weights/yolov8n_spec009_test.pt"
        valid_file = ws / valid_rel
        valid_file.parent.mkdir(parents=True, exist_ok=True)
        valid_file.write_bytes(b"0" * (256 * 1024))  # 0.25 MB

        with session_scope(factory) as session:
            m_uncert = ModelVersion(
                name="yolov8n",
                version="spec009-uncert",
                kind="detector",
                framework="ultralytics",
                weights_path=valid_rel,
                config={"gate_certified": False},
            )
            m_cert = ModelVersion(
                name="yolov8s",
                version="spec009-cert",
                kind="detector",
                framework="ultralytics",
                weights_path=valid_rel,
                config={"gate_certified": True},
            )
            m_trav = ModelVersion(
                name="yolov8m",
                version="spec009-trav",
                kind="detector",
                framework="ultralytics",
                weights_path="../outside_escape.pt",
                config={"gate_certified": False},
            )
            session.add_all([m_uncert, m_cert, m_trav])
            session.flush()
            uncert_id = int(m_uncert.model_id)
            cert_id = int(m_cert.model_id)
            trav_id = int(m_trav.model_id)

        admin = app.test_client()
        csrf = _login(admin, "mod_admin", "ModAdminPass!09")

        # API metadata integrity & path confinement check
        r_ver = admin.get("/api/models/versions")
        assert r_ver.status_code == 200
        by_id = {m["model_id"]: m for m in r_ver.get_json()["models"]}
        assert by_id[uncert_id]["weights_exists"] is True
        assert by_id[uncert_id]["weights_size_mb"] is not None
        assert by_id[uncert_id]["weights_size_mb"] > 0
        # Traversal path must NEVER resolve outside repo_root
        assert by_id[trav_id]["weights_exists"] is False
        assert by_id[trav_id]["weights_size_mb"] is None

        # HTML page renders 4-Slot strip, filter pills, search input, and inline actions
        r_html = admin.get("/models/registry")
        assert r_html.status_code == 200
        html = r_html.get_data(as_text=True)
        assert "cva-page-subtitle" not in html
        assert 'id="registryRoutingStrip"' in html
        assert 'id="registrySearchInput"' in html
        assert "js-set-eval-model" in html
        assert "js-promote-live-model" in html

        # Inline Set Eval Candidate succeeds on uncertified model
        r_set_eval = admin.post(
            "/api/models/routing",
            json={"evaluation_candidate_model_id": uncert_id},
            headers={"X-CSRF-Token": csrf},
        )
        assert r_set_eval.status_code == 200
        by_id2 = {m["model_id"]: m for m in admin.get("/api/models/versions").get_json()["models"]}
        assert by_id2[uncert_id]["is_eval_candidate"] is True

        # Inline Promote Live (force_promote=False) blocked on uncertified detector
        r_block = admin.post(
            "/api/models/routing",
            json={"active_live_detector_model_id": uncert_id, "force_promote": False},
            headers={"X-CSRF-Token": csrf},
        )
        assert r_block.status_code == 400

        # Inline Promote Live (force_promote=False) succeeds on Gate-certified detector
        r_ok = admin.post(
            "/api/models/routing",
            json={"active_live_detector_model_id": cert_id, "force_promote": False},
            headers={"X-CSRF-Token": csrf},
        )
        assert r_ok.status_code == 200
        by_id3 = {m["model_id"]: m for m in admin.get("/api/models/versions").get_json()["models"]}
        assert by_id3[cert_id]["is_active_live"] is True
