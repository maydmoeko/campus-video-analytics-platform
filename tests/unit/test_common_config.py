"""[REQ-CVA-06] Unit tests for `video_analytics.common.config` and `video_analytics.common.logging`.

Verifies:
  * YAML loading with `${VAR:-default}` and `${VAR}` interpolation + `ENC(v1$...)` secret resolution
  * GTX 1080 Pascal GP104 `FP32` guard (`half=False` enforced; `half=True` rejected)
  * 6-class campus taxonomy `{0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}`
  * Relative weights_path check and counting_lines / tracker typed config validation
  * Structured UTC logging with automatic redaction of URL credentials and `ENC(...)` tokens
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pytest

from video_analytics.common.config import (
    EXPECTED_CAMPUS_CLASSES,
    ConfigValidationError,
    load_counting_lines_config,
    load_db_config,
    load_model_config,
    load_tracker_config,
    load_yaml_config,
)
from video_analytics.common.logging import configure_logging, get_logger
from video_analytics.common.security import encrypt_secret

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestConfigLoader:
    """[REQ-CVA-06] Configuration loader, FP32 guard, and structured logging tests."""

    def test_req_cva_06_load_yaml_and_fp32_guard(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """[REQ-CVA-06] Load repo model.yaml, interpolate env vars, and enforce GTX 1080 FP32 guard."""
        # 1. Real repository configs/model.yaml must load cleanly with half=False
        model_cfg = load_model_config(REPO_ROOT / "configs" / "model.yaml")
        assert model_cfg.scale == "yolov8s"
        assert model_cfg.half is False
        assert model_cfg.imgsz == 640
        assert model_cfg.classes == EXPECTED_CAMPUS_CLASSES
        assert model_cfg.weights_path == "models/weights/yolov8s.pt"

        # 2. Environment placeholder interpolation (${VAR:-default}) + ENC(v1$...) support
        master_key = "test-master-key-for-config-loader"
        monkeypatch.setenv("APP_MASTER_KEY", master_key)
        monkeypatch.setenv("CUSTOM_YOLO_DEVICE", "cpu")
        enc_token = encrypt_secret("s3cr3t-rtsp", master_key)
        monkeypatch.setenv("TEST_RTSP_SECRET", enc_token)

        sample_yaml = tmp_path / "sample.yaml"
        sample_yaml.write_text(
            "runtime:\n"
            "  device: '${CUSTOM_YOLO_DEVICE:-cuda:0}'\n"
            "  fallback_port: '${UNSET_PORT_XYZ:-9000}'\n"
            "  rtsp_pass: '${TEST_RTSP_SECRET}'\n",
            encoding="utf-8",
        )
        loaded = load_yaml_config(sample_yaml)
        assert loaded["runtime"]["device"] == "cpu"
        assert loaded["runtime"]["fallback_port"] == "9000"
        assert loaded["runtime"]["rtsp_pass"] == "s3cr3t-rtsp"

        # 3. GTX 1080 Pascal GP104 guard: half=true MUST raise ConfigValidationError
        bad_fp16 = tmp_path / "bad_fp16.yaml"
        bad_fp16.write_text(
            "model:\n"
            "  scale: yolov8s\n"
            "  weights_path: models/weights/yolov8s.pt\n"
            "  imgsz: 640\n"
            "  conf_threshold: 0.25\n"
            "  iou_threshold: 0.45\n"
            "  device: cuda:0\n"
            "  half: true\n"
            "  classes: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="FP32"):
            load_model_config(bad_fp16)

        # 4. Wrong class map must raise ConfigValidationError
        bad_classes = tmp_path / "bad_classes.yaml"
        bad_classes.write_text(
            "model:\n"
            "  scale: yolov8s\n"
            "  weights_path: models/weights/yolov8s.pt\n"
            "  half: false\n"
            "  classes: {0: person, 1: car}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="classes"):
            load_model_config(bad_classes)

        # 5. Absolute weights_path must raise ConfigValidationError
        bad_path = tmp_path / "bad_path.yaml"
        bad_path.write_text(
            "model:\n"
            "  scale: yolov8s\n"
            "  weights_path: C:/abs/yolov8s.pt\n"
            "  half: false\n"
            "  classes: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="relative"):
            load_model_config(bad_path)

    def test_req_cva_06_counting_lines_tracker_and_db_configs(self, tmp_path: Path) -> None:
        """[REQ-CVA-06] Validate real repo tracking.yaml, counting_lines.yaml, and db.yaml."""
        trk_cfg = load_tracker_config(REPO_ROOT / "configs" / "tracking.yaml")
        assert trk_cfg.tracker_type == "bytetrack"
        assert trk_cfg.track_buffer == 30
        assert trk_cfg.fuse_score is True

        cams = load_counting_lines_config(REPO_ROOT / "configs" / "counting_lines.yaml")
        assert "gate_a_cam_01" in cams
        gate_a = cams["gate_a_cam_01"]
        assert gate_a.source_type == "file"
        assert len(gate_a.lines) == 1
        assert gate_a.lines[0].name == "main_gate_line"
        assert gate_a.lines[0].in_direction == "negative"
        assert gate_a.lines[0].coordinates == ((150, 420), (1130, 420))

        db_cfg = load_db_config(REPO_ROOT / "configs" / "db.yaml", expand_env=False)
        assert "DATABASE_URL" in db_cfg.url
        assert db_cfg.pool_pre_ping is True

        # Invalid in_direction must raise ConfigValidationError
        bad_lines = tmp_path / "bad_lines.yaml"
        bad_lines.write_text(
            "cameras:\n"
            "  cam1:\n"
            "    source_type: file\n"
            "    lines:\n"
            "      - name: l1\n"
            "        frame_width: 1280\n"
            "        frame_height: 720\n"
            "        coordinates: [{x: 0, y: 100}, {x: 500, y: 100}]\n"
            "        in_direction: sideways\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="in_direction"):
            load_counting_lines_config(bad_lines)

    def test_req_cva_06_logger_utc_and_secret_redaction(self) -> None:
        """[REQ-CVA-06] Structured logger formats UTC timestamps and masks URL passwords & ENC(...)."""
        buf = io.StringIO()
        configure_logging(level="INFO", stream=buf, force=True)
        log = get_logger("video_analytics.test_redaction")

        log.info(
            "Connecting to postgresql+psycopg2://postgres:SuperSecret123@127.0.0.1:5445/campus_analytics "
            "with token ENC(v1$abcdef123456)"
        )
        output = buf.getvalue()
        assert "SuperSecret123" not in output
        assert "abcdef123456" not in output
        assert "***REDACTED***" in output
        assert "Z " in output or "+00:00" in output
        assert isinstance(log, logging.Logger)

