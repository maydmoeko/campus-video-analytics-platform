"""TDD integration tests for SPEC-017 Wave 4 (`[REQ-017-09]` – `[REQ-017-13]`).

Covers:
  * `[REQ-017-09]`: Dynamic topbar camera breadcrumb (no hardcoded `gateA_main`), truthful live
    connection status pill with exponential backoff & 401/MJPEG reconnect recovery, and logout
    flash rendering on `/login`.
  * `[REQ-017-10]`: On-premise local-only CCTV confidentiality notice, ADR-0006 Admin-only copy
    clarity on `/admin/users`, `Sign In` recovery button on `403.html`, and `noopener noreferrer`.
  * `[REQ-017-11]`: Same-origin URL hardening (`safeRelUrl`), `extractConditionSelect` ->
    `lightingBucketSelect` sync, Batch vs Single extraction mode badge + 250-frame cap notice,
    `sessions.html` deduplicated clip select & single feedback region, and `models_evaluation.html`
    E1-E4 export link sync.
  * `[REQ-017-12]`: Deduplicated `verify_dataset_manifest()` caching in `DatasetStudioService`,
    lazy Explorer tree load, and delta-gated Live Monitor `/api/events` polling.
  * `[REQ-017-13]`: Dynamic `1+N` Live Matrix driven by configured RTSP cameras and user-bound
    video records (no hardcoded 7-slot standby limit), watch-list bind/unbind UI, and live stream
    header sync without desync on tile click.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tests.integration.test_ux_spec017_wave1 import _assert_page_a11y_clean, _login_admin
from tests.integration.test_ux_spec017_wave2 import wave2_app  # noqa: F401
from video_analytics.dashboard.services import dataset_service as ds_svc_mod


class TestSpec017Wave4:
    """TDD verification for SPEC-017 Wave 4 (`[REQ-017-09]` – `[REQ-017-13]`)."""

    def test_req_017_09_truthful_telemetry_backoff_mjpeg_reconnect_and_login_flash(
        self, wave2_app
    ) -> None:
        """`[REQ-017-09]` Dynamic topbar camera, live connection pill with backoff/401/MJPEG reconnect, and login flash messages."""
        app, _ws = wave2_app
        client = app.test_client()
        csrf = _login_admin(client)

        live_html = client.get("/monitor/live").get_data(as_text=True)
        _assert_page_a11y_clean(live_html, "/monitor/live")
        assert 'id="topbarActiveCamera"' in live_html
        assert 'id="globalConnStatusPill"' in live_html
        assert 'id="globalConnStatusText"' in live_html
        assert 'id="mjpegReconnectOverlay"' in live_html
        assert 'id="mjpegReconnectBtn"' in live_html

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "setGlobalConnState" in dash_js
        assert "pollBackoffMs" in dash_js
        assert "mjpegReconnectBtn" in dash_js

        # Logout flash message must render visibly on /login
        out_resp = client.post("/logout", data={"csrf_token": csrf}, follow_redirects=True)
        assert out_resp.status_code == 200
        login_html = out_resp.get_data(as_text=True)
        _assert_page_a11y_clean(login_html, "/login")
        assert "Signed out cleanly." in login_html

    def test_req_017_10_responsible_ux_privacy_notice_and_clean_admin_rbac(
        self, wave2_app
    ) -> None:
        """`[REQ-017-10]` Local-only campus privacy notice, clear Admin-only RBAC copy, and 403 Sign In CTA."""
        app, _ws = wave2_app
        client = app.test_client()
        _login_admin(client)

        live_html = client.get("/").get_data(as_text=True)
        assert 'id="localOnlyPrivacyNotice"' in live_html
        assert "On-Premise Only" in live_html

        users_html = client.get("/admin/users").get_data(as_text=True)
        _assert_page_a11y_clean(users_html, "/admin/users")
        assert "ADR-0006" in users_html
        assert 'role="status" aria-live="polite"' in users_html

        err403_src = (
            Path(app.root_path) / "templates" / "errors" / "403.html"
        ).read_text(encoding="utf-8")
        assert "views.login" in err403_src or "auth.login" in err403_src
        assert "Sign In" in err403_src

        ann_src = (
            Path(app.root_path) / "templates" / "data_studio" / "annotate.html"
        ).read_text(encoding="utf-8")
        assert 'rel="noopener noreferrer"' in ann_src

    def test_req_017_11_dom_hardening_extraction_sync_sessions_and_eval_exports(
        self, wave2_app
    ) -> None:
        """`[REQ-017-11]` Same-origin media URL guard, lighting sync, Batch mode notice, sessions dedupe, and eval export sync."""
        app, _ws = wave2_app
        client = app.test_client()
        _login_admin(client)

        ann_html = client.get("/annotate").get_data(as_text=True)
        assert 'id="extractModeIndicator"' in ann_html
        assert "250" in ann_html  # Discloses 250-frame/clip cap

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)
        assert "syncConditionToLightingBucket" in ann_js
        assert "syncExtractModeIndicator" in ann_js

        sessions_html = client.get("/data/sessions").get_data(as_text=True)
        _assert_page_a11y_clean(sessions_html, "/data/sessions")
        assert 'id="scanFeedbackBanner"' not in sessions_html
        assert 'id="scanRawFeedback" class="small cva-muted mb-2" role="status" aria-live="polite"' in sessions_html

        eval_html = client.get("/models/evaluation").get_data(as_text=True)
        _assert_page_a11y_clean(eval_html, "/models/evaluation")
        assert 'id="evalExportCsvLink"' in eval_html
        assert 'id="evalExportLatexLink"' in eval_html

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "safeRelUrl(" in dash_js
        assert "evalExportCsvLink" in dash_js

    def test_req_017_12_ssr_manifest_cache_lazy_explorer_and_gated_events_polling(
        self, wave2_app
    ) -> None:
        """`[REQ-017-12]` Deduplicate verify_dataset_manifest per dataset state, lazy Explorer load, and delta-gated /api/events polling."""
        app, ws = wave2_app
        ds_dir = ws / "data" / "datasets" / "campus6"
        # Create a valid v2 freeze_manifest.json so both load_dataset_studio_context and list_datasets verify it
        (ds_dir / "freeze_manifest.json").write_text(
            '{"manifest_hash_version": 2, "manifest_sha256": "' + ("c" * 64) + '", "metadata_sha256": "' + ("d" * 64) + '"}',
            encoding="utf-8",
        )

        client = app.test_client()
        _login_admin(client)

        call_count = {"n": 0}

        def _fake_verify(dataset_dir, *, expected_sha256=None, repo_root=None):
            call_count["n"] += 1
            return {
                "manifest_sha256": "c" * 64,
                "metadata_sha256": "d" * 64,
                "thesis_eval_ready": False,
            }

        with patch.object(ds_svc_mod, "verify_dataset_manifest", side_effect=_fake_verify):
            resp = client.get("/dataset")
            assert resp.status_code == 200
            # load_dataset_studio_context + list_datasets (with frozen record) must hit cache -> <= 1 verify call!
            assert call_count["n"] == 1, f"Expected 1 cached verify_dataset_manifest call, got {call_count['n']}"

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "lastFeedSignature" in dash_js

    def test_req_017_13_dynamic_1_plus_n_live_matrix_rtsp_and_bound_video_records(
        self, wave2_app
    ) -> None:
        """`[REQ-017-13]` Live Monitor provides a clip/RTSP picker dropdown in toolbar, does NOT auto-dump all raw clips as tiles, and renders L-shaped 1+N matrix for RTSP + user-bound clips."""
        app, ws = wave2_app
        # Create 3 synthetic clips to verify they appear in the toolbar picker dropdown, NOT dumped as grid tiles by default
        from tests.integration.test_ux_spec017_wave1 import _write_synthetic_clip

        for idx in (1, 2, 3):
            _write_synthetic_clip(
                ws / f"data/datasets/video_records/2026-12-14_am/dev_clip_{idx}.mp4",
                fps=10.0,
                frames=4,
            )

        client = app.test_client()
        _login_admin(client)

        live_html = client.get("/monitor/live").get_data(as_text=True)
        _assert_page_a11y_clean(live_html, "/monitor/live")
        assert 'data-matrix-mode="1+n"' in live_html
        assert "Standby Slot" not in live_html
        assert 'id="liveSourcePickerSelect"' in live_html
        assert 'id="pinCurrentSourceBtn"' in live_html
        assert 'id="toggleBindSourcesBtn"' in live_html
        assert 'id="bindSourcesPanel"' in live_html
        assert 'id="liveMatrixCountReadout"' in live_html

        # Dev clips must appear in the toolbar dropdown picker, NOT auto-dumped into #liveOptionCamerasGrid
        picker_start = live_html.index('id="liveSourcePickerSelect"')
        picker_end = live_html.index("</select>", picker_start)
        picker_html = live_html[picker_start:picker_end]
        assert "dev_clip_1.mp4" in picker_html
        assert "dev_clip_2.mp4" in picker_html

        grid_start = live_html.index('id="liveOptionCamerasGrid"')
        grid_end = live_html.index('id="optionCameraBankBar"', grid_start)
        grid_html = live_html[grid_start:grid_end]
        assert "dev_clip_1.mp4" not in grid_html
        assert "dev_clip_2.mp4" not in grid_html

        # CSS must preserve L-shaped grid (display: contents on .cva-option-cameras-wrap) with 1+0 full-width fallback
        css = client.get("/static/css/theme.css").get_data(as_text=True)
        assert 'data-has-options="false"' in css
        assert 'data-has-bottom-row="false"' in css
        assert '.cva-cctv-matrix[data-matrix-mode="1+n"] {\n  display: flex;' not in css

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "cva-live-bound-sources" in dash_js
        assert "for (let slot = 1; slot <= 7; slot++)" not in dash_js
        assert "liveSourcePickerSelect" in dash_js
        assert "renderBindSourcesChecklist" in dash_js
        assert "data-has-options" in dash_js
