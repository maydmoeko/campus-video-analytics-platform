"""TDD integration tests for SPEC-017 Wave 2 (`[REQ-017-05]` & `[REQ-017-06]`).

Covers:
  * `[REQ-017-05]`: M1 Dataset Studio readiness & coverage cockpit (`thesis_eval_ready` blocker
    checklist, `metadata_sha256`, `eval_reviewed`/`eval_total` progress, Day vs Low-Light lighting
    inventory, realized 64/20/16 ratios + boundary buffer drops, sparse-clip/class warnings, and
    `require_thesis_grade` toggle on Freeze).
  * `[REQ-017-06]`: Unified accessible confirmation modal (`role="dialog"`, `aria-modal="true"`)
    and live toast region (`role="status"`, `aria-live="polite"`) guarding all high-impact actions
    (`Accept All`, `Mark Empty`, `Auto-Label`, `Freeze`, `Cancel Training`, `Force`-bypass,
    `Promote Live`, `Stop Stream`) plus post-freeze edit warning banner on `/annotate`.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest
from sqlalchemy import text

from tests.integration.test_ux_spec017_wave1 import _assert_page_a11y_clean, _login_admin
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL, Dataset
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def wave2_app(tmp_path: Path):
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    ds_dir = ws / "data" / "datasets" / "campus6"
    for sub in ("images", "labels", "splits"):
        (ds_dir / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")

    # Seed M1 profile_report.json, annotations_meta.json, and freeze_manifest.json (v2 with blockers)
    (ds_dir / "splits" / "train.txt").write_text("images/f001.jpg\nimages/f002.jpg\n", encoding="utf-8")
    (ds_dir / "splits" / "val.txt").write_text("images/f003.jpg\n", encoding="utf-8")
    (ds_dir / "splits" / "test.txt").write_text("", encoding="utf-8")
    (ds_dir / "annotations_meta.json").write_text(
        json.dumps(
            {
                "frames": {
                    "f001.jpg": {"condition": "day", "lighting_bucket": "day", "time_of_day_subtag": "afternoon", "label_source": "human", "reviewed": True},
                    "f002.jpg": {"condition": "day", "lighting_bucket": "day", "label_source": "human", "reviewed": True},
                    "f003.jpg": {"condition": "day", "lighting_bucket": "day", "label_source": "bulk_accepted", "reviewed": True},
                }
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "profile_report.json").write_text(
        json.dumps(
            {
                "splits": {"train": 2, "val": 1, "test": 0},
                "total_images": 3,
                "total_boxes": 6,
                "realized_split_ratios": {"train": 0.667, "val": 0.333, "test": 0.0},
                "boundary_buffer_count": 4,
                "sparse_clips": ["clip_sparse_001"],
                "coverage_gaps": ["missing_lighting_bucket:low_light"],
                "class_coverage_warnings": ["bus missing in val/test"],
                "clip_coverage_warnings": ["clip_sparse_001 has <3 segments"],
                "class_distribution": {
                    "total_boxes": 6,
                    "imbalance_ratio": 2.0,
                    "counts": {"person": 4, "bicycle": 0, "car": 2, "motorcycle": 0, "bus": 0, "truck": 0},
                    "shares_pct": {"person": 66.7, "bicycle": 0.0, "car": 33.3, "motorcycle": 0.0, "bus": 0.0, "truck": 0.0},
                    "rare_classes": ["bicycle", "motorcycle", "bus", "truck"],
                    "by_split": {
                        "train": {"person": 3, "bicycle": 0, "car": 1, "motorcycle": 0, "bus": 0, "truck": 0},
                        "val": {"person": 1, "bicycle": 0, "car": 1, "motorcycle": 0, "bus": 0, "truck": 0},
                        "test": {"person": 0, "bicycle": 0, "car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
                    },
                },
                "class_counts": {"person": 4, "bicycle": 0, "car": 2, "motorcycle": 0, "bus": 0, "truck": 0},
                "class_counts_by_split": {"train": {}, "val": {}, "test": {}},
                "condition_counts": {"day": 3},
                "empty_label_images": {"total": 0, "pct": 0.0, "by_split": {"train": 0, "val": 0, "test": 0}},
                "box_size_distribution": {"small": 1, "medium": 3, "large": 2, "by_class": {}},
                "per_session_counts": [],
                "near_duplicates": {"max_hamming": 4, "session_split_overlaps": [], "cross_split_pairs": []},
                "annotation_issues": {"total": 0, "counts_by_type": {}, "items": []},
            }
        ),
        encoding="utf-8",
    )

    db_url = f"sqlite:///{(tmp_path / 'wave2.db').as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)

    with session_scope(factory) as session:
        seed_seminar2_defaults(session, repo_root=ws)
        ensure_user(
            session,
            username="ux_admin",
            email="ux_admin@ucsy.local",
            password_plaintext="SyntheticUxAdmin!2026",
            role_name="Admin",
        )
        session.add(
            Dataset(
                name="campus6",
                version="v2.0-frozen",
                data_yaml_path="data/datasets/campus6/data.yaml",
                status="frozen",
                manifest_sha256="c" * 64,
            )
        )
        session.add(
            Dataset(
                name="campus6",
                version="v2.1-draft",
                data_yaml_path="data/datasets/campus6/data.yaml",
                status="draft",
            )
        )

    app = create_app(
        {
            "TESTING": True,
            "UI_PROFILE": "seminar2",
            "DATABASE_URL": db_url,
            "REPO_ROOT": str(ws),
        }
    )
    try:
        yield app, ws
    finally:
        app.extensions["service_container"].shutdown()
        engine.dispose()


class TestSpec017Wave2:
    """TDD verification for SPEC-017 Wave 2 (`[REQ-017-05]` & `[REQ-017-06]`)."""

    def test_req_017_05_dataset_m1_readiness_blockers_lighting_and_freeze_toggle(
        self, wave2_app
    ) -> None:
        """`[REQ-017-05]` Dataset Studio renders explicit thesis_eval_ready blockers, eval review progress, lighting inventory, split ratios, warnings, and require_thesis_grade toggle."""
        app, _ws = wave2_app
        client = app.test_client()
        _login_admin(client)

        ds_html = client.get("/dataset").get_data(as_text=True)
        _assert_page_a11y_clean(ds_html, "/dataset")

        for expected in (
            'id="m1ReadinessCockpit"',
            'id="m1BlockerList"',
            'id="m1EvalProgressBar"',
            'id="m1LightingInventory"',
            'id="freezeRequireThesisCheck"',
            "missing_lighting_bucket:low_light",
            "clip_sparse_001",
            "bus missing in val/test",
            "metadata_sha256",
        ):
            assert expected in ds_html, f"Missing M1 readiness/coverage element: {expected}"

        # Must explicitly explain why dataset is blocked (test split empty + bulk_accepted val frame)
        assert "Test split is empty" in ds_html
        assert "bulk_accepted" in ds_html

        # Freeze JS must send require_thesis_grade from #freezeRequireThesisCheck
        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "freezeRequireThesisCheck" in dash_js
        assert "require_thesis_grade" in dash_js

    def test_req_017_06_unified_confirm_modal_toast_region_and_post_freeze_guard(
        self, wave2_app
    ) -> None:
        """`[REQ-017-06]` Base layout provides accessible confirmation dialog + toast live region, high-impact actions call cvaConfirm, and /annotate warns when frozen dataset exists."""
        app, _ws = wave2_app
        client = app.test_client()
        _login_admin(client)

        ann_html = client.get("/annotate").get_data(as_text=True)
        _assert_page_a11y_clean(ann_html, "/annotate")

        # Shared modal & live toast region rendered via base.html
        for expected in (
            'id="cvaToastRegion"',
            'aria-live="polite"',
            'id="cvaConfirmDialog"',
            'role="dialog"',
            'aria-modal="true"',
            'id="cvaConfirmTitle"',
            'id="cvaConfirmMessage"',
            'id="cvaConfirmCancelBtn"',
            'id="cvaConfirmOkBtn"',
            'id="postFreezeMutationBanner"',
        ):
            assert expected in ann_html, f"Missing modal/toast/post-freeze guardrail: {expected}"

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "window.cvaConfirm" in dash_js
        assert "window.cvaToast" in dash_js
        # High-impact handlers must invoke cvaConfirm
        for anchor in (
            "Freeze Dataset Version?",
            "Cancel Training Job?",
            "Bypass 4-Gate Certification?",
            "Promote Model to Live?",
            "Stop Active Stream?",
        ):
            assert anchor in dash_js, f"Missing cvaConfirm guardrail copy in dashboard.js: {anchor}"

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)
        for anchor in (
            "Bulk Accept Remaining Labels?",
            "Mark Frame Empty?",
            "Overwrite Existing Labels?",
        ):
            assert anchor in ann_js, f"Missing cvaConfirm guardrail copy in annotator.js: {anchor}"
