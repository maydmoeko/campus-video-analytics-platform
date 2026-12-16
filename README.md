# Campus Video Analytics Platform (`campus-video-analytics-platform`)

GPU server inference pipeline, reproducible thesis benchmark suite (`E1`–`E4`), and hardened Flask 3.x web dashboard for the M.C.Sc. thesis:

> **Deep Learning-Based Real-Time Vehicle and Human Detection, Tracking and Counting System for Campus Monitoring**  
> **Presented by:** Ma May D Moe Ko (`M.C.Sc-BIS_52`)  
> **Supervisor:** Prof. Dr. Thin Lai Lai Thein, Data Analytics Lab, University of Computer Studies, Yangon (UCSY)

---

## Quickstart

```bash
# 1. Create .venv and install core dependencies + editable `cva` package
make install

# 2. Configure local PostgreSQL 18 connection in .env (owner-only 0600 permissions)
make configure-env

# 3. Create DB (if needed), apply Alembic 0001..0006 migrations, and seed defaults
make db-setup

# 4. Provision an Admin account and launch the dashboard on http://127.0.0.1:5050
.venv/bin/flask --app video_analytics.dashboard.app create-user --username admin --email admin@ucsy.edu.mm --role Admin
make start
```

For NVIDIA GPU fine-tuning and 4-Gate MOT evaluation (`ultralytics`, `scipy`, `motmetrics`, `cvat-sdk`), install a Pascal `sm_61`-compatible CUDA PyTorch wheel per [`requirements-gpu.txt`](requirements-gpu.txt) (`cu121` on Python `3.10–3.12` or `cu126` on Python `3.13`; avoid `cu128+` on GTX 1080), run `make install-ml`, and verify GPU readiness with `python scripts/preflight_cuda_sm61.py`.

---

## Domain-First Clean Architecture (`src/video_analytics/`)

```text
campus-video-analytics-platform/
├── configs/                        # Immutable YAML defaults (model, tracking, counting_lines, db, lifecycle)
├── data/runtime/                   # Gitignored UI runtime overrides (lifecycle.override.yaml)
├── docker/                         # Non-root production Dockerfile.server (/healthz) & CPU-only CVAT stack
├── docs/                           # Diátaxis guides, ADRs, Specs, Mermaid ERD, and synced PostgreSQL DDL
├── experiments/E1..E4/             # Reproducible thesis experiment configurations
├── migrations/versions/            # Reversible Alembic migrations 0001..0006
├── scripts/                        # Thin <=20-line `cva` compatibility shims + ops/benchmark utilities (`run_icca_experiments.py`, `purge_invalid_eval_runs.py`, `preflight_cuda_sm61.py`)
├── src/video_analytics/
│   ├── capture/                    # RTSP/file/webcam OpenCV ingestion & LatestFrame ring buffer
│   ├── cli/                        # Unified `cva` CLI dispatcher
│   ├── common/                     # Config, centralized paths.py, AES-256-GCM security, hardware & locks
│   ├── counting/                   # Directional VirtualLineCounter (centroid/bottom_center, hysteresis)
│   ├── dashboard/                  # Flask 3.x app factory, 7 blueprints, typed ServiceContainer & templates/
│   ├── dataset/                    # Campus6 frame sampling, anti-leakage splits, Data Vault & CVAT bridge
│   ├── detection/                  # YOLOv8n/s/m detector & LAB-CLAHE photometric preconditioner
│   ├── evaluation/                 # 4-Gate certification (T1..T4), E1..E4 recorder & CSV/LaTeX exports
│   ├── pipeline/                   # Singleton PipelineOrchestrator & CLI runner
│   ├── storage/                    # Domain-split ORM `models/` & `repositories/` (sole SQL boundary)
│   ├── tracking/                   # FPS-scaled ByteTrack wrapper
│   └── training/                   # Hardware-aware YOLOv8 trainer (FP32 on Pascal, AMP on Tensor-Core)
└── tests/                          # Shared `conftest.py` + unit & integration requirement-linked suites
```

---

## Unified `cva` CLI Summary

| Command | Purpose |
| :--- | :--- |
| `cva serve [--prod]` | Start Flask dev server or hardened Waitress WSGI server (`CVA_ENV=production`, port `5050`) |
| `cva db-init [--create-tables]` | Ensure PostgreSQL database exists and optionally initialize SQLite tables + views |
| `cva seed` | Idempotently seed RBAC roles, 6 Campus6 classes, camera, models, and counting lines |
| `cva pipeline --video <clip>` | Run offline clip or RTSP `decode -> detect -> track -> count -> store` pipeline |
| `cva dataset <subcmd>` | Sample frames (`extract`), build splits (`split`), ingest exports, or run 6-point `profile` |
| `cva train` | Fine-tune `yolov8n`/`s`/`m` on a frozen Campus6 dataset (`--dry-run` supported on CPU) |
| `cva evaluate --experiment E1..E4` | Run 4-Gate certification (`--auto-eval`) or record E1–E4 benchmarks & export LaTeX/CSV |
| `cva encrypt-secret` | Encrypt or `--verify` salted `AES-256-GCM` `ENC(v1$...)` secrets for `.env` |
| `cva configure-env` | Interactive hidden-input PostgreSQL `.env` writer (`chmod 0600`) |
| `cva health` | Emit JSON summary of host GPU/CPU precision, DB dialect, CVAT config, and free disk |

---

## Documentation Hub

- **[Documentation Index (Diátaxis)](docs/index.md)**
- **[System Architecture](ARCHITECTURE.md)** & **[ADR-0005](docs/adr/0005-domain-first-clean-architecture-and-unified-cli.md)**
- **[Local Setup & CLI Guide](docs/how-to/local-setup-and-cli.md)** | **[Dataset, CVAT & Training Guide](docs/how-to/dataset-cvat-and-training.md)**
- **[Database Schema & Mermaid ERD](docs/reference/database-erd.md)** | **[CLI & HTTP API Reference](docs/reference/cli-and-api.md)**
- **[Contributing](CONTRIBUTING.md)** | **[Security Policy](SECURITY.md)** | **[Changelog](CHANGELOG.md)**
