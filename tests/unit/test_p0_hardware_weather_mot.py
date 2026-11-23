"""Stage 0 P0 Thesis Evidence Workflow tests (`[REQ-006-HW]`, `[REQ-006-01..04]`).

Verifies:
  1. Dynamic host GPU/CPU hardware detection (`detect_host_hardware`), Pascal GTX 1080
     minimum-spec baseline vs Tensor-Core FP16/AMP scaling, `GET /api/system/hardware`,
     and live dashboard hardware telemetry rendering.
  2. All-weather robustness: train-only synthetic `night`/`fog`/`rain` augmentation
     (preserving YOLO boxes & zero val/test leakage) + adaptive fog/darkness preconditioning.
  3. MOT 1.1 GT parser (`load_mot11_gt_sequence`) wired into `scripts/evaluate.py --tracking-gt`.
  4. Local folder storage hygiene (`data/tracking_gt/*` gitignored except `.gitkeep`),
     `requirements-gpu.txt`, LAN IP redaction in experiment exports, and E4 direct-first config.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class TestStage0P0Tooling:
    """Red -> Green verification for Stage 0 hardware, all-weather, MOT GT, and privacy tooling."""

    def test_req_006_hw_dynamic_gpu_cpu_detection_precision_and_dashboard_api(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-006-HW]` Auto-detect live GPU/CPU specs, scale Tensor-Core AMP, and expose in dashboard."""
        from seed_db import seed_seminar2_defaults
        import train as train_cli
        from video_analytics.common.config import ConfigValidationError
        from video_analytics.common.hardware import (
            HostHardwareProfile,
            build_hardware_profile,
            detect_host_hardware,
        )
        from video_analytics.dashboard import create_app
        from video_analytics.dashboard.auth import ensure_user
        from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL
        from video_analytics.storage.session import (
            build_engine,
            build_session_factory,
            session_scope,
        )

        # 1. Live host probe always returns valid CPU/RAM fields cleanly even without GPU
        live_hw = detect_host_hardware(force_refresh=True)
        assert isinstance(live_hw, HostHardwareProfile)
        assert live_hw.cpu_cores_logical >= 1
        assert live_hw.ram_total_gb > 0.0
        assert live_hw.min_gpu_baseline.startswith("NVIDIA GeForce GTX 1080")
        assert live_hw.precision_badge in {"CPU", "FP32", "FP16/AMP"}

        # 2. Synthetic profile matrix: CPU-only vs GTX 1080 Pascal (CC 6.1) vs RTX 4070 Laptop (CC 8.9)
        cpu_prof = build_hardware_profile(
            cpu_name="Intel Core i7",
            cpu_cores_logical=12,
            ram_total_gb=16.0,
            gpu_name=None,
            vram_gb=None,
            compute_capability=None,
        )
        assert cpu_prof.has_cuda is False
        assert cpu_prof.recommended_device == "cpu"
        assert cpu_prof.supports_tensor_core_fp16 is False
        assert cpu_prof.recommended_amp is False
        assert cpu_prof.meets_min_gpu_spec is False
        assert cpu_prof.precision_badge == "CPU"

        gtx_prof = build_hardware_profile(
            cpu_name="Intel Core i7",
            cpu_cores_logical=8,
            ram_total_gb=16.0,
            gpu_name="NVIDIA GeForce GTX 1080",
            vram_gb=8.0,
            compute_capability=(6, 1),
        )
        assert gtx_prof.has_cuda is True
        assert gtx_prof.recommended_device == "cuda:0"
        assert gtx_prof.supports_tensor_core_fp16 is False
        assert gtx_prof.recommended_amp is False
        assert gtx_prof.recommended_half is False
        assert gtx_prof.meets_min_gpu_spec is True
        assert gtx_prof.recommended_batch_size == 8
        assert gtx_prof.precision_badge == "FP32"

        rtx_prof = build_hardware_profile(
            cpu_name="AMD Ryzen 9",
            cpu_cores_logical=16,
            ram_total_gb=32.0,
            gpu_name="NVIDIA GeForce RTX 4070 Laptop GPU",
            vram_gb=12.0,
            compute_capability=(8, 9),
        )
        assert rtx_prof.has_cuda is True
        assert rtx_prof.supports_tensor_core_fp16 is True
        assert rtx_prof.recommended_amp is True
        assert rtx_prof.recommended_half is True
        assert rtx_prof.meets_min_gpu_spec is True
        assert rtx_prof.recommended_batch_size == 16
        assert rtx_prof.precision_badge == "FP16/AMP"
        assert "RTX 4070" in rtx_prof.gpu_short_name

        # 3. train.build_train_kwargs preserves Pascal FP32 guard by default, unlocks AMP on Tensor-Core GPUs, and supports all_weather
        ds_dir = tmp_path / "data" / "datasets" / "campus6"
        ds_dir.mkdir(parents=True)
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
            "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="FP32"):
            train_cli.build_train_kwargs(
                scale="yolov8s",
                data_yaml="data/datasets/campus6/data.yaml",
                amp=True,
                repo_root=tmp_path,
            )
        amp_kwargs = train_cli.build_train_kwargs(
            scale="yolov8s",
            data_yaml="data/datasets/campus6/data.yaml",
            amp=True,
            allow_tensor_core_amp=True,
            profile="all_weather",
            repo_root=tmp_path,
        )
        assert amp_kwargs["amp"] is True
        assert amp_kwargs["hsv_v"] >= 0.50
        assert amp_kwargs["erasing"] >= 0.30

        # 4. Dashboard exposes GET /api/system/hardware and live specs in /admin/health (not hardcoded GTX 1080)
        ws = tmp_path / "ws"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        (ws / "data" / "datasets" / "campus6").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
        db_url = f"sqlite:///{(tmp_path / 'hw_dash.db').as_posix()}"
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
                username="hw_admin",
                email="hw_admin@ucsy.edu.mm",
                password_plaintext="HwAdminPass!99",
                role_name="Admin",
            )
        app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
        try:
            client = app.test_client()
            login_html = client.get("/login").get_data(as_text=True)
            import re

            csrf = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', login_html).group(1)
            assert client.post(
                "/login",
                data={"username": "hw_admin", "password": "HwAdminPass!99", "csrf_token": csrf},
                follow_redirects=True,
            ).status_code == 200

            hw_resp = client.get("/api/system/hardware")
            assert hw_resp.status_code == 200
            hw_json = hw_resp.get_json()
            assert hw_json["cpu_cores_logical"] >= 1
            assert hw_json["ram_total_gb"] > 0
            assert "precision_badge" in hw_json

            health_html = client.get("/admin/health").get_data(as_text=True)
            assert hw_json["precision_badge"] in health_html or hw_json["precision_summary"] in health_html
            assert str(hw_json["cpu_cores_logical"]) in health_html
        finally:
            app.extensions["dashboard_runtime"].shutdown()
            engine.dispose()

    def test_req_006_weather_synthetic_augmentation_anti_leakage_and_adaptive_dehaze(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-006-01]` Train-only synthetic night/fog/rain augmentation preserves boxes & zero split leakage; adaptive dehaze restores fog."""
        from video_analytics.dataset.weather_augment import (
            apply_fog,
            apply_night,
            apply_overcast_rain,
            augment_train_split_all_weather,
        )
        from video_analytics.detection.photometric import PhotometricPreconditioner

        # Build synthetic 3-image dataset (2 train, 1 val, 1 test)
        ds_dir = tmp_path / "data" / "datasets" / "campus6"
        (ds_dir / "images").mkdir(parents=True)
        (ds_dir / "labels").mkdir(parents=True)
        (ds_dir / "splits").mkdir(parents=True)

        base_img = np.zeros((240, 320, 3), dtype=np.uint8)
        base_img[:, :] = (120, 145, 130)
        base_img[80:170, 90:210] = (40, 60, 190)  # High-contrast vehicle patch

        for name in ("gateA_20220517_c01_f000001", "gateA_20220517_c02_f000001", "gateA_20220517_c03_f000001"):
            cv2.imwrite(str(ds_dir / "images" / f"{name}.jpg"), base_img)
            (ds_dir / "labels" / f"{name}.txt").write_text("2 0.468750 0.520833 0.375000 0.375000\n", encoding="utf-8")

        (ds_dir / "splits" / "train.txt").write_text(
            "data/datasets/campus6/images/gateA_20220517_c01_f000001.jpg\n", encoding="utf-8"
        )
        (ds_dir / "splits" / "val.txt").write_text(
            "data/datasets/campus6/images/gateA_20220517_c02_f000001.jpg\n", encoding="utf-8"
        )
        (ds_dir / "splits" / "test.txt").write_text(
            "data/datasets/campus6/images/gateA_20220517_c03_f000001.jpg\n", encoding="utf-8"
        )

        # Deterministic transforms check
        rng = np.random.default_rng(42)
        night_img = apply_night(base_img, rng)
        fog_img = apply_fog(base_img, rng)
        rain_img = apply_overcast_rain(base_img, rng)
        assert float(night_img.mean()) < float(base_img.mean()) * 0.55
        assert float(fog_img.std()) < float(base_img.std())
        assert rain_img.shape == base_img.shape

        # Augment train split only -> val.txt and test.txt MUST remain untouched
        summary = augment_train_split_all_weather(
            ds_dir,
            repo_root=tmp_path,
            conditions=("night", "fog", "rain"),
            seed=42,
        )
        assert summary["generated_images"] == 3
        train_lines = [l for l in (ds_dir / "splits" / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        val_lines = [l for l in (ds_dir / "splits" / "val.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        test_lines = [l for l in (ds_dir / "splits" / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(train_lines) == 4
        assert val_lines == ["data/datasets/campus6/images/gateA_20220517_c02_f000001.jpg"]
        assert test_lines == ["data/datasets/campus6/images/gateA_20220517_c03_f000001.jpg"]
        for cond in ("night", "fog", "rain"):
            lbl_copy = ds_dir / "labels" / f"gateA_20220517_c01_f000001_syn_{cond}.txt"
            assert lbl_copy.is_file()
            assert lbl_copy.read_text(encoding="utf-8").strip() == "2 0.468750 0.520833 0.375000 0.375000"

        # Inference-side adaptive weather dehazing restores contrast on foggy frames while leaving clean daylight untouched
        precond = PhotometricPreconditioner(
            enable_low_light_clahe=True,
            enable_weather_dehaze=True,
            clahe_luma_threshold=65.0,
        )
        dehazed, fog_mode = precond.apply_adaptive_weather(fog_img)
        assert fog_mode == "fog_dehaze"
        assert float(dehazed.std()) > float(fog_img.std())

        _, night_mode = precond.apply_adaptive_weather(night_img)
        assert night_mode == "low_light_clahe"

        # Clean high-contrast daylight image passes through untouched
        _, day_mode = precond.apply_adaptive_weather(base_img)
        assert day_mode == "passthrough"

    def test_req_006_mot11_gt_loader_and_gate_t3_integration(self, tmp_path: Path) -> None:
        """`[REQ-006-03]` Parse CVAT MOT 1.1 gt.txt cleanly into GateEvaluationRunner sequence_gt_tracks."""
        from video_analytics.evaluation.gate_runner import load_mot11_gt_sequence

        gt_file = tmp_path / "gt.txt"
        # MOT 1.1: frame(1-based), id, bb_left, bb_top, bb_width, bb_height, conf, class_id(1-based), visibility
        gt_file.write_text(
            "1, 10, 100.0, 200.0, 80.0, 60.0, 1, 3, 1.0\n"  # frame 0, track 10, class 3->2 (car), xyxy=(100,200,180,260)
            "1, 11, 300.0, 150.0, 40.0, 90.0, 0, 1, 1.0\n"  # conf=0 ignored
            "2, 10, 110.0, 205.0, 80.0, 60.0, 1, 3, 1.0\n"  # frame 1
            "2, 12, 400.0, 300.0, 50.0, 100.0, 1, 1, 1.0\n",  # frame 1, class 1->0 (person)
            encoding="utf-8",
        )

        seq = load_mot11_gt_sequence(gt_file, num_frames=3, one_based_class_ids=True)
        assert len(seq) == 3
        assert len(seq[0]) == 1
        assert seq[0][0] == (10, 2, (100.0, 200.0, 180.0, 260.0))
        assert len(seq[1]) == 2
        assert seq[1][1] == (12, 0, (400.0, 300.0, 450.0, 400.0))
        assert seq[2] == []

    def test_req_006_tracking_gt_gitignore_sanitized_export_and_gpu_manifest(self) -> None:
        """`[REQ-006-02..04]` Keep tracking_gt local/gitignored, redact LAN IPs in exports, and provide requirements-gpu.txt + E4 direct-first config."""
        from video_analytics.evaluation.thesis_export import sanitize_clip_ref_for_export

        gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        assert "data/tracking_gt/*" in gitignore_text
        assert "!data/tracking_gt/.gitkeep" in gitignore_text

        ignored = subprocess.run(
            ["git", "check-ignore", "-q", "data/tracking_gt/clip01_gt.txt"],
            cwd=str(REPO_ROOT),
            check=False,
        )
        assert ignored.returncode == 0
        kept = subprocess.run(
            ["git", "check-ignore", "-q", "data/tracking_gt/.gitkeep"],
            cwd=str(REPO_ROOT),
            check=False,
        )
        assert kept.returncode != 0

        gpu_req = REPO_ROOT / "requirements-gpu.txt"
        assert gpu_req.is_file()
        gpu_text = gpu_req.read_text(encoding="utf-8")
        for pkg in ("torch", "ultralytics", "motmetrics", "cvat-sdk"):
            assert pkg in gpu_text

        sanitized = sanitize_clip_ref_for_export(
            "data/raw/video_records/2022-05-17_pm/vlc-record-2022-05-17-16h57m24s-rtsp___192.168.10.2_554_cam_realmonitor-.mp4"
        )
        assert "192.168.10.2" not in sanitized
        assert "2022-05-17" in sanitized

        e4_cfg = yaml.safe_load(
            (REPO_ROOT / "experiments" / "E4_realtime" / "config.yaml").read_text(encoding="utf-8")
        )
        assert e4_cfg["experiment"]["direct_first"] is True
        assert "PI3_RELAY_RTSP_URL" in str(e4_cfg)
        assert "PI3_RELAY_RTSP_URL" in (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
