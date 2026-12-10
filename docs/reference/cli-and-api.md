# Reference: Unified `cva` CLI & HTTP API

## 1. Unified `cva` Console Entrypoint (`video_analytics.cli:main`)

| Subcommand | Key Flags | Description |
| :--- | :--- | :--- |
| `cva serve` | `--host`, `--port 5050`, `--prod`, `--threads 8` | Run Flask dev server or Waitress WSGI (`CVA_ENV=production`). |
| `cva db-init` | `--ensure-db`, `--create-tables`, `--database-url` | Bootstrap PostgreSQL database or SQLite schema + `v_count_validations` view. |
| `cva seed` | `--ensure-db`, `--create-tables`, `--database-url` | Idempotently seed RBAC roles, 6 classes, camera, models, and counting lines. |
| `cva pipeline` | `--video`, `--camera`, `--max-frames`, `--output-video`, `--no-jpeg` | Execute `OpenCVVideoSource -> PipelineOrchestrator` and persist 3NF crossings. |
| `cva dataset` | `extract`, `split`, `ingest-export`, `profile`, `augment-weather`, `check-local` | Campus6 frame extraction, session-grouped splits, health report, and train weather synthesis. |
| `cva train` | `--scale`, `--dataset-id`, `--epochs`, `--precision auto\|fp32\|amp`, `--dry-run` | Hardware-safe YOLOv8 fine-tuning with GPU file lock & `ModelVersion` registration. |
| `cva evaluate` | `--experiment E1..E4`, `--auto-eval`, `--export-csv`, `--export-latex` | Run 4-Gate certification or persist `E1`–`E4` benchmarks and export CSV/LaTeX tables. |
| `cva encrypt-secret` | `--verify ENC_TOKEN` | Encrypt or verify salted `AES-256-GCM` `ENC(v1$...)` secrets. |
| `cva configure-env` | `--env-file` | Prompt for PostgreSQL credentials without echo and write `.env` (`0600`). |
| `cva health` | `--database-url` | Print JSON hardware, precision, DB dialect, CVAT, and disk summary. |

Legacy `scripts/*.py` files (`seed_db.py`, `run_pipeline.py`, `prepare_dataset.py`, `train.py`, `evaluate.py`, `encrypt_secret.py`, `configure_env.py`) remain available as `<= 20`-line compatibility shims.

---

## 2. Flask Operational CLI (`flask --app video_analytics.dashboard.app <cmd>`)

- `flask create-user --username <name> --email <email> --role Admin`
- `flask db-init [--create-tables]`
- `flask seed`
- `flask health`

---

## 3. HTTP Blueprint Endpoints (`src/video_analytics/dashboard/blueprints/`)

All state-mutating `POST`/`PUT` routes require a valid `X-CSRF-Token` header or `csrf_token` form field.

| Blueprint | Routes | Required Role | Purpose |
| :--- | :--- | :---: | :--- |
| `auth` | `GET/POST /login`, `POST /logout` | Public / Auth | Session sign-in (`HTTP 429` throttle on abuse) & sign-out. |
| `monitor` | `GET /healthz` | Public | Lightweight `SELECT 1` readiness probe (`200` `{"status":"ok","db":"ok"}` / `503`). |
| `monitor` | `GET /`, `/monitor/live`, `/monitor/events`, `/reports`, `/video_feed` | `Admin` | Overview, MJPEG stream, filtered crossing events, and Chart.js reports. |
| `monitor` | `GET /api/stats`, `/api/events`, `/api/reports/summary`, `/api/reports/export.csv` | `Admin` | Real-time telemetry JSON, 3NF paginated events, and formula-safe CSV export. |
| `pipeline` | `GET /pipeline/{runs,lines,sources}`, `/api/pipeline/runs` | `Admin` | Stream control UI, line calibration, and run history. |
| `pipeline` | `POST /api/pipeline/{start,stop}`, `POST/PUT /api/pipeline/lines` | `Admin` | Start/stop background stream worker and update virtual gate lines. |
| `experiments` | `GET /experiments`, `/api/experiments`, `/api/experiments/export.{csv,tex}` | `Admin` | Read-only `E1`–`E4` benchmark comparison + RFC 4180 CSV & Booktabs LaTeX export. |
| `data_studio` | `GET /data/sessions`, `/vault`, `/annotate`, `/dataset` + `/api/data/*`, `/api/vault/*`, `/api/datasets*`, `/api/annotation-tasks*` | `Admin` | Session scan, Data Vault media/upload, CPU CVAT ZIP export/import, and dataset freeze. |
| `models_ml` | `GET /models/{training,evaluation,registry}` + `/api/training/jobs*`, `/api/models/*`, `/api/evaluate/run` | `Admin` | Subprocess GPU training, curves/log tail, cancellation, 4-Gate runner, and live promotion. |
| `admin` | `GET /admin/{users,health}`, `/settings` + `/api/admin/*`, `/api/settings` | `Admin` | RBAC user provisioning, lockout unlock, detector thresholds, and system health. |
| `admin` | `GET /api/system/hardware` | `Admin` | Detected host GPU/CPU/RAM and precision profile. |

Only the `Admin` role is provisioned or authorized. `0006` disables existing
non-Admin accounts and removes their role rows; re-enable an account only after
an Admin explicitly provisions it with the Admin role.
