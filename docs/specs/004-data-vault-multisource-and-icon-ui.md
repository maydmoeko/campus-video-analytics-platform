# Specification (`SPEC-004`): Project Data Vault, Multi-Source Video Upload/Stream Ingestion & Icon-First Minimalist UI

- **Spec ID:** `SPEC-004`
- **Title:** Unified Project Data & Model Vault, Multi-Source Video Upload/Stream Ingestion (`File` / `CCTV RTSP` / `Webcam` / `Phone`) & Icon-First Minimalist UI
- **Author:** `HTA`
- **Date:** `2026-11-12`
- **Task Cost Class:** `Class L: Full Spec`
- **AI Boundary Tier:** `Tier 2: Human Approval Required`
- **Status:** `APPROVED`

---

## Part A: Core Specification

### 1. Problem & Goal (and Non-Goals)
- **Problem Statement:** Repository datasets and model artifacts (`data/raw/video_records/`, `data/raw/legacy_classification_crops/`, `data/raw/web_supplement/`, `data/datasets/campus6/`, `data/tracking_gt/`, `models/weights/`, `models/training/`) cannot be browsed or visually previewed in the web UI; `Admin` cannot upload custom videos or ingest live webcam/phone/CCTV streams directly into annotation and training; and UI pages contain verbose subtitle/helper prose instead of an icon-first minimalist interface ("လိုတိုရှင်း").
- **Goals:**
  1. Expose all 6 project data/model categories in an `Admin`-only **Data Vault (`/vault`)** with fast `os.scandir` pagination (`< 15 ms`) and HTTP `206` Range media previewing.
  2. Enable multipart video uploads (`POST /api/media/upload` -> `data/raw/uploads/<YYYY-MM-DD>/`) and live stream/camera ingestion (`rtsp://`, `http(s)://` LAN phone streams with SSRF defense, `webcam:0..3`, and browser `MediaRecorder`) for annotation, training, and live counting.
  3. Streamline all platform templates into an **Icon-First Minimalist UI** (`16px` stroke SVG icons + 1–2 word micro-labels + `title` tooltips, zero verbose paragraphs, `#cvaWorkspace`-only scroll).
- **Non-Goals:**
  - Mutating `data/raw/video_records/2022-05-17_pm/` (`22` canonical thesis clips remain strictly read-only).
  - Granting `/vault` or upload/capture permissions to the read-only `Viewer` role.

### 2. Numbered Requirements & Testable Acceptance Criteria

- **`[REQ-CVA-22]` Unified Project Data & Model Vault (`Admin`-Only):**
  - **Given** project data and model directories under `repo_root`
  - **When** `Admin` queries `GET /vault`, `GET /api/vault/assets`, or `GET /api/vault/media`
  - **Then** category counts and paginated items (`raw_videos`, `train_data`, `val_data`, `test_data`, `pretrained_models`, `trained_models`) are returned, media previews support HTTP `206 Partial Content`, path-traversal / non-media prefix requests fail with `400`, and `Viewer` receives `403`.

- **`[REQ-CVA-23]` Validated Local Video File Upload (`POST /api/media/upload`):**
  - **Given** a multipart video upload (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`) from `Admin`
  - **When** `POST /api/media/upload` processes the file
  - **Then** it writes atomically inside `data/raw/uploads/<YYYY-MM-DD>/`, verifies OpenCV readability (`cv2.VideoCapture`), deletes corrupt/non-video uploads (`400`), and returns `{repo_path, width, height, fps, frame_count, size_bytes}`.

- **`[REQ-CVA-24]` Universal Stream & Camera Source Adapter (`CCTV RTSP`, `Phone HTTP`, `Webcam`, `Browser Rec`):**
  - **Given** a source URI in `{repo_file, rtsp://..., http(s)://<lan-ip>/..., webcam:0..3}`
  - **When** `parse_capture_target()`, `POST /api/annotate/capture-source`, or `POST /api/pipeline/start` runs
  - **Then** valid targets resolve cleanly while SSRF metadata/loopback HTTP targets (`169.254.0.0/16`, `127.0.0.0/8`) are blocked (`ConfigValidationError`), and live frames can be sampled directly into `data/datasets/campus6/images/` for COCO pre-annotation.

- **`[REQ-CVA-25]` One-Click Cross-Stage Clip Handoff:**
  - **Given** `?clip=<repo_path>` passed to `GET /annotate` or `GET /`
  - **When** `Admin` opens the page from `/vault` or after an upload
  - **Then** `#extractVideoInput` or `#videoSourceInput` is pre-populated with `<repo_path>`.

- **`[REQ-CVA-26]` Icon-First Minimalist UI ("လိုတိုရှင်း") & Viewport-Locked Scroll:**
  - **Given** all dashboard HTML templates
  - **When** rendered in Light or Dark mode
  - **Then** inline SVG icons (`cva-icon-svg`) + 1–2 word micro-labels replace verbose `<p class="cva-page-subtitle">` descriptions, `body.cva-app-body` keeps `overflow: hidden` (`#cvaWorkspace`-only scroll), and all `51` prior `SPEC-001`–`SPEC-003` tests remain green.

### 3. Security, Privacy & AI-Boundary Check
- Zero access to `.env` or `note.txt`; strict repo-root + media-prefix allowlist; SSRF link-local/loopback block; OpenCV decode verification on uploaded files.

### 4. Traceability Matrix
- `tests/unit/test_vault_and_media_sources.py` (`[REQ-CVA-22]`, `[REQ-CVA-24]`)
- `tests/integration/test_vault_upload_and_icon_ui.py` (`[REQ-CVA-22]`, `[REQ-CVA-23]`, `[REQ-CVA-24]`, `[REQ-CVA-25]`, `[REQ-CVA-26]`)

---

## Part B: Extended Architecture Notes

### 5–10. Operational Summary
- **Categories:** `raw_videos`, `train_data`, `val_data`, `test_data`, `pretrained_models`, `trained_models`.
- **Upload Storage:** `data/raw/uploads/<YYYY-MM-DD>/` (`MAX_UPLOAD_MB` default `512`).
- **Performance Target:** Paginated `os.scandir` vault queries complete in `< 15 ms` for `3,000+` files.
- **Rollback:** Revert `SPEC-004` routes/templates cleanly with zero database schema migration required.

