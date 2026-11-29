"""Interactive, zero-leak helper to save DATABASE_URL into local .env.

Prompts for PostgreSQL host, port, database, username, and password (with hidden
typing via getpass), URL-encodes special characters safely, and writes a clean
UTF-8 `DATABASE_URL=postgresql+psycopg2://...` entry to `.env` without echoing
secrets to the terminal or shell history.
"""

from __future__ import annotations

import getpass
from pathlib import Path
from urllib.parse import quote_plus

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = REPO_ROOT / ".env"


def main() -> int:
    print("Configure local PostgreSQL connection for campus-video-analytics-platform")
    host = input("PostgreSQL host [localhost]: ").strip() or "localhost"
    port = input("PostgreSQL port [5432]: ").strip() or "5432"
    dbname = input("Database name [campus_monitoring_system]: ").strip() or "campus_monitoring_system"
    user = input("PostgreSQL username [postgres]: ").strip() or "postgres"
    password = getpass.getpass("PostgreSQL password (typing hidden): ")

    encoded_user = quote_plus(user)
    encoded_pw = quote_plus(password) if password else ""
    auth = f"{encoded_user}:{encoded_pw}" if password else encoded_user
    db_url = f"postgresql+psycopg2://{auth}@{host}:{port}/{dbname}"

    kept_lines: list[str] = []
    if ENV_PATH.exists():
        for raw_line in ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                kept_lines.append(raw_line)
            elif "=" in stripped and not stripped.startswith("DATABASE_URL="):
                kept_lines.append(raw_line)

    kept_lines.append(f"DATABASE_URL={db_url}")
    ENV_PATH.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    print(f"Saved DATABASE_URL to {ENV_PATH} (host={host}:{port}, db={dbname}, user={user}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

