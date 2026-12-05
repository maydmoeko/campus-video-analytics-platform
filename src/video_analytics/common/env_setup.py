"""Interactive zero-leak `.env` configurator with strict `0600` owner-only permissions (`[REQ-011-07]`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import getpass
import os
from pathlib import Path
import re
import secrets
import sys
from urllib.parse import quote

from video_analytics.common.paths import get_repo_root

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_LINE_KEY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


def write_env_file_securely(env_path: Path, content: str) -> None:
    """Atomically write `.env` with owner-only `0600` permissions (`rw-------`) on POSIX hosts."""
    target = Path(env_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = content if content.endswith("\n") else (content + "\n")

    if sys.platform == "win32":
        target.write_text(text, encoding="utf-8")
        return

    tmp_target = target.parent / f".{target.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    fd = os.open(
        str(tmp_target),
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    try:
        os.write(fd, text.encode("utf-8"))
        os.fsync(fd)
    except Exception:
        os.close(fd)
        tmp_target.unlink(missing_ok=True)
        raise
    os.close(fd)
    os.chmod(tmp_target, 0o600)
    os.replace(tmp_target, target)
    os.chmod(target, 0o600)


def upsert_env_variable(env_path: Path, key: str, value: str) -> None:
    """Update or append `KEY=VALUE` inside `env_path` while preserving comments and `0600` mode."""
    clean_key = str(key).strip()
    if not _ENV_KEY_RE.match(clean_key):
        raise ValueError(f"Invalid environment variable name: {key!r}")
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ValueError(f"Environment variable value for {clean_key} must not contain CR/LF/NUL")

    kept_lines: list[str] = []
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                kept_lines.append(raw_line)
                continue
            m = _ENV_LINE_KEY_RE.match(stripped)
            if m and m.group(1) == clean_key:
                continue
            kept_lines.append(raw_line)
    kept_lines.append(f"{clean_key}={value}")
    write_env_file_securely(env_path, "\n".join(kept_lines) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Interactive CLI prompting for PostgreSQL connection settings and writing `.env` (`0600`)."""
    parser = argparse.ArgumentParser(
        prog="cva configure-env",
        description="Configure local PostgreSQL DATABASE_URL in .env securely (mode 0600).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=get_repo_root() / ".env",
        help="Target .env file path (default: <repo_root>/.env).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    env_path = Path(args.env_file).resolve()

    print("Configure local PostgreSQL connection for campus-video-analytics-platform")
    host = input("PostgreSQL host [localhost]: ").strip() or "localhost"
    port_raw = input("PostgreSQL port [5432]: ").strip() or "5432"
    try:
        port_num = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid PostgreSQL port {port_raw!r}; expected 1..65535.") from exc
    if not (1 <= port_num <= 65535):
        raise ValueError(f"PostgreSQL port out of range: {port_num} (expected 1..65535).")

    dbname = (
        input("Database name [campus_monitoring_system]: ").strip()
        or "campus_monitoring_system"
    )
    user = input("PostgreSQL username [postgres]: ").strip() or "postgres"
    password = getpass.getpass("PostgreSQL password (typing hidden): ")

    encoded_user = quote(user, safe="")
    encoded_pw = quote(password, safe="") if password else ""
    encoded_db = quote(dbname, safe="")
    auth = f"{encoded_user}:{encoded_pw}" if password else encoded_user
    db_url = f"postgresql+psycopg2://{auth}@{host}:{port_num}/{encoded_db}"

    upsert_env_variable(env_path, "DATABASE_URL", db_url)
    print(
        f"Saved DATABASE_URL to {env_path} (host={host}:{port_num}, db={dbname}, user={user})."
    )
    return 0


__all__ = ["main", "upsert_env_variable", "write_env_file_securely"]
