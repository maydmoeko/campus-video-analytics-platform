"""Standalone runnable entry point for salted AES-256-GCM password encryption.

Usage (from repository root):
    .venv\\Scripts\\python.exe scripts/encrypt_secret.py
    .venv\\Scripts\\python.exe scripts/encrypt_secret.py --verify "ENC(v1$...)"
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from video_analytics.common.security import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

