"""Failing-first (`Red -> Green`) integration tests for `SPEC-014` (`[REQ-014-01]`, `[REQ-014-03]`, `[REQ-014-04]`)."""

from __future__ import annotations

from pathlib import Path
import pytest
import cv2
import numpy as np

from tests.conftest import extract_csrf_token
from video_analytics.dashboard import create_app
from video_analytics.detection.yolo_detector import Detection
from video_analytics.evaluation import runner as eval_runner
from video_analytics.training import runner as train_runner


class _StubCocoDetector:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        return [
            Detection((0.15 * w, 0.25 * h, 0.45 * w, 0.72 * h), 0.93, 2, "car"),
            Detection((0.60 * w, 0.30 * h, 0.75 * w, 0.78 * h), 0.88, 0, "person"),
        ]


def _write_distinct_clip(dst: Path, pattern_idx: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h, w = 160, 224
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    assert writer.isOpened()
    rng = np.random.default_rng(1000 + pattern_idx)
    try:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        for qx in range(0, w, 32):
            for qy in range(0, h, 32):
                col = tuple(int(v) for v in rng.integers(15, 240, size=3))
                cv2.rectangle(img, (qx, qy), (qx + 32, qy + 32), col, -1)
        writer.write(img)
    finally:
        writer.release()


def _login(client, username: str, password: str) -> str:
    page = client.get("/login")
    csrf = extract_csrf_token(page.get_data(as_text=True))
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return extract_csrf_token(resp.get_data(as_text=True))


class TestFreezeReviewAndVerifyE2E:
    """End-to-end Seminar 2 review gate, freeze `v2`, and tamper verification before train/eval."""

    def test_req_014_03_and_01_browser_auto_label_review_freeze_and_tamper_abort_e2e(
        self, seeded_db: str, isolated_workspace: Path
    ) -> None:
        # 25 distinct clips (1 frame each) -> exact 64/20/16 segment split (16 train / 5 val / 4 test) across day/glare/night
        cond_cycle = ("day", "glare", "night")
        clips = [
            f"data/datasets/video_records/2026-12-0{(i % 3) + 1}_{cond_cycle[i % 3]}/gate_c{i + 1:02d}.mp4"
            for i in range(25)
        ]
        for idx, rel in enumerate(clips):
            _write_distinct_clip(isolated_workspace / rel, idx)

        stub = _StubCocoDetector()
        app = create_app(
            {
                "TESTING": True,
                "UI_PROFILE": "seminar2",
                "DATABASE_URL": seeded_db,
                "REPO_ROOT": str(isolated_workspace),
                "DETECTOR_OVERRIDE": stub,
                "PRE_ANNOTATOR_OVERRIDE": stub,
            }
        )
        try:
            client = app.test_client()
            csrf = _login(client, "synthetic_admin", "SyntheticAdmin!2026")
            headers = {"X-CSRF-Token": csrf}

            # Verify Seminar 2 /annotate renders the accessible review button
            ann_html = client.get("/annotate").get_data(as_text=True)
            assert "acceptFrameReviewBtn" in ann_html

            all_extracted: list[str] = []
            for idx, rel in enumerate(clips):
                cond = cond_cycle[idx % 3]
                r = client.post(
                    "/api/annotate/extract",
                    json={
                        "video_path": rel,
                        "native_fps": 10.0,
                        "sample_fps": 10.0,
                        "camera_prefix": "gateA",
                        "condition": cond,
                    },
                    headers=headers,
                )
                assert r.status_code == 200
                all_extracted.extend(r.get_json()["extracted_images"])

            auto_r = client.post(
                "/api/annotate/auto-label",
                json={"images": all_extracted, "model_scale": "yolov8s", "persist": True},
                headers=headers,
            )
            assert auto_r.status_code == 200

            fin_r = client.post("/api/annotate/finalize", json={}, headers=headers)
            assert fin_r.status_code == 200
            splits = fin_r.get_json()["splits"]
            assert splits["train"] >= 1 and splits["val"] >= 1 and splits["test"] >= 1

            ds_r = client.post(
                "/api/datasets",
                json={"name": "campus6", "version": "v_spec014"},
                headers=headers,
            )
            assert ds_r.status_code == 201
            ds_id = int(ds_r.get_json()["dataset_id"])

            # 1. Freezing MUST fail closed (400) while val/test frames have unreviewed auto labels
            blocked_freeze = client.post(
                f"/api/datasets/{ds_id}/freeze", json={}, headers=headers
            )
            assert blocked_freeze.status_code == 400
            assert "review" in blocked_freeze.get_json()["error"].lower()

            # 2. Unauthenticated callers cannot mark frames reviewed (401 under ADR-0006 Admin-only RBAC)
            unauth_client = app.test_client()
            u_csrf = extract_csrf_token(unauth_client.get("/login").get_data(as_text=True))
            assert (
                unauth_client.post(
                    "/api/annotate/review",
                    json={"images": all_extracted, "reviewed": True},
                    headers={"X-CSRF-Token": u_csrf},
                ).status_code
                == 401
            )

            # 3. Admin individually saves human-reviewed boxes via /api/annotate/save (SPEC-016: bulk review marks bulk_accepted, individual review satisfies thesis val/test freeze)
            for fname in all_extracted:
                save_r = client.post(
                    "/api/annotate/save",
                    json={
                        "image_name": fname,
                        "boxes": [
                            {"class_id": 2, "xc": 0.30, "yc": 0.48, "w": 0.30, "h": 0.47},
                            {"class_id": 0, "xc": 0.675, "yc": 0.54, "w": 0.15, "h": 0.48},
                        ],
                    },
                    headers=headers,
                )
                assert save_r.status_code == 200

            ok_freeze = client.post(
                f"/api/datasets/{ds_id}/freeze", json={}, headers=headers
            )
            assert ok_freeze.status_code == 200
            frz_data = ok_freeze.get_json()
            assert frz_data["status"] == "frozen"
            assert frz_data["thesis_eval_ready"] is True

            # 4. Tamper with one .txt label on disk -> both cva train AND evaluate-gates abort fail-closed!
            lbl_files = sorted(
                (isolated_workspace / "data" / "datasets" / "campus6" / "labels").glob("*.txt")
            )
            assert lbl_files
            orig_lbl_txt = lbl_files[0].read_text(encoding="utf-8")
            lbl_files[0].write_text("0 0.123456 0.500000 0.200000 0.200000\n", encoding="utf-8")

            with pytest.raises(ValueError, match="manifest|mismatch|tamper"):
                train_runner.main(
                    [
                        "--scale",
                        "yolov8n",
                        "--dataset-id",
                        str(ds_id),
                        "--epochs",
                        "1",
                        "--dry-run",
                        "--repo-root",
                        str(isolated_workspace),
                        "--database-url",
                        seeded_db,
                    ]
                )

            eval_bad = client.post(
                "/api/evaluate/run",
                json={"clip_ref": clips[0]},
                headers=headers,
            )
            assert eval_bad.status_code == 400
            assert "manifest" in eval_bad.get_json()["error"].lower()

            with pytest.raises(ValueError, match="manifest|mismatch|tamper"):
                eval_runner.main(
                    [
                        "--database-url",
                        seeded_db,
                        "--repo-root",
                        str(isolated_workspace),
                        "--experiment",
                        "E1",
                        "--detector-name",
                        "yolov8s",
                        "--dataset-yaml",
                        "data/datasets/campus6/data.yaml",
                        "--split-name",
                        "test",
                        "--precision",
                        "0.90",
                    ]
                )

            # 5. Restore label -> train dry-run verifies frozen manifest cleanly
            lbl_files[0].write_text(orig_lbl_txt, encoding="utf-8")
            rc = train_runner.main(
                [
                    "--scale",
                    "yolov8n",
                    "--dataset-id",
                    str(ds_id),
                    "--epochs",
                    "1",
                    "--dry-run",
                    "--repo-root",
                    str(isolated_workspace),
                    "--database-url",
                    seeded_db,
                ]
            )
            assert rc == 0
        finally:
            app.extensions["service_container"].shutdown()
