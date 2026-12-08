# SPEC-015: Unified Live Monitor, Frames & Auto-Label Studio, Dataset Explorer, and Interactive Counting Line

- **Status:** Implemented (`feat/second-seminar-core`)
- **Scope:** `Live Monitor`, `Frames & Auto-Label`, `Dataset Studio`, `VirtualLineCounter`, and `PipelineControlService`
- **Data Classification:** Source code, configuration templates, and synthetic tests = `Internal`; recorded campus gate CCTV clips and extracted frames = **`Confidential`** (strict local disk residency; zero credential exposure in HTML or JSON payloads).

---

## 1. Problem, Goal & Non-Goals

- **Problem:** Prior to `SPEC-015`:
  1. `Overview` (`/`) and `Live Gate` (`/live`, `/monitor/live`) split telemetry across two partial screens, placed stream controls below the video stage, lacked an integrated camera/clip matrix, and hid background worker exceptions.
  2. `Frames & Auto-Label` exposed ad-hoc `Upload`, `Webcam`, and `Phone` pills, substituted fixed `25.0` `native_fps` when probing variable-FPS clips, checked `boxes.length > 0` instead of `has_label_file` (re-queuing `0`-box empty frames indefinitely during batch runs), retired interactive browser box editing (`410`), left PostgreSQL/SQLite `dataset_splits` unsynchronized after `Build Splits`, and tripped coarse `9×8` `dHash <= 4` duplicate checks across distinct clips from a stationary campus CCTV camera.
  3. `Dataset Studio` lacked a unified file-explorer folder hierarchy to inspect `raw`, `train`, `val`, `test`, unassigned drafts, frozen `.snapshots/`, `tracking_gt/`, and `models/` assets in place.
  4. Gate counting lines could not be drawn or dragged interactively with mouse/touch on the video canvas and updated `coordinates` without updating `(frame_width, frame_height)`, causing `1920×1080` vs `1280×720` scaling drift.
- **Non-Goals:** Database schema migrations (existing 3NF `cameras`, `counting_lines`, `datasets`, and `dataset_splits` tables already store all required fields) or external cloud storage upload integrations.

---

## 2. Numbered Requirements (`[REQ-015-01]` – `[REQ-015-10]`)

| Req ID | Requirement | Verification Target |
| :--- | :--- | :--- |
| `[REQ-015-01]` | Unify `/`, `/live`, and `/monitor/live` under a single **`Live Monitor`** header with `#liveControlToolbar` (`Stream`, `Stop`, `Pause`, `Fullscreen`, `Counting Line`, `+ Camera`, status, and `#livePipelineErrorBanner`) strictly above `#liveStreamStage`, aligning active run KPIs while retaining cumulative camera totals and exposing `last_error` in `/api/stats`. | `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-02]` | Render the responsive L-shaped CCTV camera matrix (`Main Camera` `#liveStreamStage` + surrounding `Option Camera 1..7` `#liveOptionCamerasGrid` with bank pagination, WebKit/standard fullscreen CSS, `/api/monitor/sources`, `/api/monitor/source-preview`, and `POST /api/monitor/cameras` with zero `.env` credential leakage) alongside paginated `All / In / Out / Inside` tracking & counting events and `Campus6` class totals. | `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-03]` | Permanently remove `Upload`, `Webcam`, and `Phone` source modes from `Frames & Auto-Label` and `Live Monitor`, keeping `Source Clip` + `Direct YOLO Labels Import (.zip)` on `/annotate` and rejecting `webcam:` / `http(s)://` sources on `POST /api/pipeline/start` (`400`). | `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-04]` | Upgrade `Source Clip` (`#extractVideoInput`) to a session-grouped selector with probed FPS, resolution, duration, extracted frame counts (`GET /api/annotate/clip-info`), and multi-clip batch extraction; rename labels to **`Sample FPS`** and **`Extract Frames`** and auto-detect real clip `CAP_PROP_FPS` when `native_fps` is omitted. | `tests/unit/test_spec015_core_logic.py`, `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-05]` | Cache `models/weights/yolov8s.pt` under `.venv` (`ultralytics` + `torch`), enforce FP32 inference via `quantize=32` on Ultralytics `>=8.4` (with `half=False` fallback on `8.1`–`8.3` so zero `'half' is deprecated` warnings are emitted), fail cleanly with actionable JSON `400` errors when custom weights are missing, always persist COCO predictions from the browser (`persist=True`), and track `has_label_file` so `0`-box empty frames are marked `Empty` (`is_hard_negative=True`) without endless batch re-runs. | `tests/unit/test_spec015_core_logic.py`, `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-06]` | Exclude unlabeled draft images by default during `Build Splits` (`POST /api/annotate/finalize`), synchronize `splits/{train,val,test}.txt` counts into mutable draft `dataset_splits`, preserve condition tags in `profile_report.json`, emit multi-clip guidance when `< 3` clip groups exist, and distinguish stationary-CCTV distinct-traffic frames (`128×72` local patch verification) from genuine duplicates during `Freeze`. | `tests/unit/test_spec015_core_logic.py`, `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-07]` | Enable mouse and touch (`PointerEvent`) bounding-box drawing, selection, movement, 8-handle resizing, deletion, 6-class reassignment, condition tagging, **`Mark Empty`**, **`Save`**, and **`Save & Next`** (`POST /api/annotate/save` writing `labels/<stem>.txt` with `label_source="human"`, `reviewed=True`). | `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-08]` | Add the **`Dataset Explorer`** tab (`#tab-explorer` / `#panel-explorer`) and Admin-only `/api/dataset/explorer/{tree,inspect,media}` endpoints covering `raw`, virtual `train/val/test/unassigned` split views, active `dataset` files, `.snapshots/`, `tracking_gt/`, and `models/`, strictly confined to allowlisted roots (`400` on `.env`, `configs/`, `src/`, `data/runtime/`, or path traversal). | `tests/unit/test_spec015_core_logic.py`, `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-09]` | Provide mouse and touch (`PointerEvent`) counting-line drawing, endpoint/segment dragging, `Flip IN`, numeric `(X, Y)` fine-tuning, exact `object-fit: contain` letterbox/pillarbox coordinate mapping, `(frame_width, frame_height)` persistence, per-camera defaults plus optional per-clip overrides (`data/runtime/counting_line_overrides.json`), and thread-safe active counter updates (`GET/POST /api/pipeline/lines`). | `tests/unit/test_spec015_core_logic.py`, `tests/integration/test_spec015_live_annotate_dataset_e2e.py` |
| `[REQ-015-10]` | Pass `100%` of `make check` (`compileall` + unit and integration suites) and maintain single-`<h1>`, labeled-control, and `.form-select` accessibility invariants across all modified screens. | `tests/integration/test_spec015_live_annotate_dataset_e2e.py`, `tests/integration/test_ui_polish_and_accessibility.py` |

---

## 3. Architecture & Coordinate Mapping Notes

- **Letterbox / Pillarbox Mapping (`compute_contain_viewport`):** Given container `(cw, ch)` and intrinsic video `(vw, vh)`, `scale = min(cw / vw, ch / vh)`, `offset_x = (cw - vw * scale) / 2`, `offset_y = (ch - vh * scale) / 2`, and `X = clamp(round((cx - offset_x) / scale), 0, vw)`, `Y = clamp(round((cy - offset_y) / scale), 0, vh)`.
- **Overlay Separation:** `#countingLineCanvas` is hidden (`d-none`) whenever the line editor is closed so live MJPEG frames rendered by `draw_analytics_hud()` never display duplicate line overlays.
- **Stationary-CCTV Anti-Leakage (`filter_stationary_cctv_distinct_traffic_pairs`):** Cross-split pairs from distinct clip groups that collide on `9×8` `dHash <= 4` due to an identical static gate background are compared on a `128×72` grayscale grid (`12×16` patches of `6×8` pixels); pairs with localized foreground vehicle/pedestrian differences (`max_patch_mad >= 7.5` or `top16_diff >= 24.0`) pass `Freeze`, whereas genuine duplicate or re-encoded frames remain blocked.
