# Reference: Configuration & Runtime Overrides

## 1. Configuration File Precedence

| File | Tracked in Git | Purpose |
| :--- | :---: | :--- |
| `configs/model.yaml` | Yes | Default YOLOv8 scale (`yolov8s`), `imgsz=640`, thresholds, `half: false` guard, and 6-class COCO mapping. |
| `configs/tracking.yaml` | Yes | ByteTrack thresholds, `track_buffer`, `lost_hold_seconds`, and `min_track_frames`. |
| `configs/counting_lines.yaml` | Yes | Camera source definitions and virtual gate line pixel coordinates / `in_direction`. |
| `configs/db.yaml` | Yes | Fallback `${DATABASE_URL:-...}` connection string, SQL echo, and `pool_pre_ping`. |
| `configs/lifecycle.yaml` | Yes | Immutable repository defaults for 4-slot YOLOv8 routing, FPS sampling, LAB-CLAHE, promotion gates, and CVAT URL. |
| `data/runtime/lifecycle.override.yaml` | **No** (gitignored) | Runtime UI overrides written by `ModelRoutingService` (`POST /api/models/routing`). |
| `.env` | **No** (gitignored, `0600`) | Local secrets (`DATABASE_URL`, `FLASK_SECRET_KEY`, RTSP credentials, CVAT DB password). |

### Lifecycle Overlay Behavior (`[REQ-011-06]`)
- `load_lifecycle_config()` loads `configs/lifecycle.yaml` and deep-merges `data/runtime/lifecycle.override.yaml` when present.
- All hardware and schema guards (including `amp: false` and `half: false` on Pascal GP104) execute **after** merging, so invalid runtime overrides fail closed with `ConfigValidationError`.
- Resetting UI overrides to repository defaults requires only removing `data/runtime/lifecycle.override.yaml`.

---

## 2. Environment Variables (`.env.example`)

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `APP_MASTER_KEY` | *(OS User Env)* | Master passphrase for `ENC(v1$...)` AES-256-GCM decryption. |
| `DATABASE_URL` | `sqlite:///data/campus_monitoring_system.db` | Supports `postgresql+psycopg2://...` with `ENC(v1$...)` password tokens. |
| `CVA_ENV` | `development` (`production` in `wsgi.py`) | Selects `DevelopmentConfig`, `TestingConfig`, or `ProductionConfig`. |
| `FLASK_SECRET_KEY` | *(Required in `production`)* | 64-hex random session signing key; `ProductionConfig` refuses missing/`CHANGE_ME*` values. |
| `FLASK_HOST` / `FLASK_PORT` | `127.0.0.1` / `5050` | Bind address and port for `cva serve` and `wsgi.py`. |
| `TRUSTED_PROXY_COUNT` | `0` | Number of trusted reverse-proxy hops for Werkzeug `ProxyFix`. |
| `CAMERA_ALLOWED_HOSTS` / `CAMERA_ALLOWED_CIDRS` | *(Empty)* | Comma-separated SSRF allowlists for campus RTSP/HTTP camera streams. |
| `YOLO_DEVICE` / `YOLO_PRECISION` | `auto` / `auto` | Auto-selects CUDA/MPS/CPU and `FP32` (Pascal) vs. `AMP` (Tensor-Core `CC >= 7.0`). |
