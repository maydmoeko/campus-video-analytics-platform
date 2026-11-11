"""Shared configuration, logging, and security utilities for `video_analytics`."""

from video_analytics.common.config import (
    EXPECTED_CAMPUS_CLASSES,
    CameraCountingConfig,
    ConfigValidationError,
    CountingLineSpec,
    DatabaseConfig,
    ModelConfig,
    TrackerConfig,
    expand_env_value,
    load_counting_lines_config,
    load_db_config,
    load_model_config,
    load_tracker_config,
    load_yaml_config,
)
from video_analytics.common.logging import (
    configure_logging,
    get_logger,
    redact_sensitive_text,
)
from video_analytics.common.security import (
    ENC_PREFIX,
    MASTER_KEY_ENV_VAR,
    SecretDecryptionError,
    decrypt_if_encrypted,
    decrypt_secret,
    encrypt_secret,
    is_encrypted_secret,
)

__all__ = [
    "CameraCountingConfig",
    "ConfigValidationError",
    "CountingLineSpec",
    "DatabaseConfig",
    "ENC_PREFIX",
    "EXPECTED_CAMPUS_CLASSES",
    "MASTER_KEY_ENV_VAR",
    "ModelConfig",
    "SecretDecryptionError",
    "TrackerConfig",
    "configure_logging",
    "decrypt_if_encrypted",
    "decrypt_secret",
    "encrypt_secret",
    "expand_env_value",
    "get_logger",
    "is_encrypted_secret",
    "load_counting_lines_config",
    "load_db_config",
    "load_model_config",
    "load_tracker_config",
    "load_yaml_config",
    "redact_sensitive_text",
]

