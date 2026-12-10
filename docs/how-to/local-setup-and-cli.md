# How-To: Local Setup, Encrypted Secrets & Unified `cva` CLI

## 1. Install Base vs. GPU/ML Extras

`pyproject.toml` separates lightweight web/DB/OpenCV dependencies from heavy GPU training libraries so clean clones install without `--no-deps` workarounds:

```bash
# Base install (Flask 3.x, SQLAlchemy 2.x, Alembic, OpenCV, Waitress, pytest)
make install

# Optional ML & CVAT overlay (install CUDA PyTorch wheel first on GPU servers)
make install-ml
```

## 2. Configure `.env` & Salted `ENC(v1$...)` Secrets

1. Export `APP_MASTER_KEY` in your OS user environment so `.env` never stores both the ciphertext and master key together:
   ```bash
   export APP_MASTER_KEY="replace-with-strong-passphrase"
   ```
2. Configure `DATABASE_URL` interactively with hidden password entry (`0600` file mode enforced automatically):
   ```bash
   cva configure-env
   ```
3. Encrypt individual passwords (`DATABASE_URL`, `CAMERA_RTSP_PASSWORD`, `DASHBOARD_ADMIN_PASSWORD`) using `PBKDF2-HMAC-SHA256` + `AES-256-GCM`:
   ```bash
   cva encrypt-secret
   cva encrypt-secret --verify "ENC(v1$...)"
   ```

## 3. Initialize Database & Seed Defaults

```bash
# Create PostgreSQL database (if absent), apply Alembic 0001..0006, and seed Admin role/classes/lines
make db-setup

# Or step-by-step via the unified CLI:
cva db-init --ensure-db
.venv/bin/alembic upgrade head
cva seed
```

For quick offline SQLite smoke tests without PostgreSQL:

```bash
cva seed --create-tables --database-url sqlite:///data/campus_monitoring_system.db
```

## 4. Run Common `cva` Workflows

```bash
# Check detected GPU/CPU precision profile, DB dialect, CVAT URL, and free disk
cva health

# Run offline video analytics pipeline on a recorded gate clip
cva pipeline --video data/raw/video_records/2022-05-17_pm/clip01.mp4 --no-jpeg

# Start development server vs. hardened Waitress WSGI production server on port 5050
make dev
cva serve --prod --host 127.0.0.1 --port 5050
```
