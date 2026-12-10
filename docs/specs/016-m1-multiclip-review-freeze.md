# SPEC-016: M1 Multi-Clip Review and Dataset Freeze

- **Status:** Approved for implementation
- **Date:** 2026-12-10
- **Scope:** Campus6 annotation, split building, count-event import, dataset freeze, and evaluation readiness
- **Authorization:** All dashboard roles and all annotation/review/build/freeze mutations are Admin-only.
- **Data handling:** Source video, extracted frames, and linked manual crossing-event CSV files remain local-only.

## Requirements

| ID | Requirement |
| :--- | :--- |
| `[REQ-016-01]` | Frame sampling persists `clip_id`, `source_video`, `frame_index`, `t_sec`, native/sample FPS, and explicit operator condition tags. A read-only inventory assigns each 60-second segment a candidate lighting bucket from the sun elevation at its midpoint: day (`>=10°`, subtag `high_sun` at `>=30°` or `low_sun` at `10–<30°`) or low_light (`twilight` at `-6–<10°`, `night` below `-6°`). It uses UTC capture start + segment-relative time and the versioned camera registry; it never infers lighting from filenames. Sidecar time marked `unsynced`, missing/unverified capture time, or provisional camera coordinates keep the authoritative bucket `unverified`; candidate values remain visible for review. A selected clip must yield at least one sampled frame. Report condition and clip coverage gaps; do not make lighting coverage a freeze gate. |
| `[REQ-016-02]` | Annotation metadata round-trips unknown keys. Canvas save stores `label_source=human` and `reviewed=true`, including intentional empty frames. Individual Accept stores human-reviewed provenance. Accept All stores `label_source=bulk_accepted`; bulk-accepted val/test frames cannot satisfy thesis readiness. |
| `[REQ-016-03]` | Admin can import a clip-level CSV with `clip_id,t_sec,line_id,class,direction`. Validate the complete CSV and reject it atomically if any row is invalid. Store local-only sidecars, list imported event counts read-only, and hash sidecars in freeze metadata. Support all six Campus6 classes; person/car/bus/truck are primary and motorcycle/bicycle supplementary. |
| `[REQ-016-04]` | Build Splits assigns each timestamped 60-second `clip_id#segment_id` group wholly to one split, using deterministic seed 42 by default. Each clip with at least three sampled segments appears in train, val, and test; clips with fewer segments are reported as coverage warnings. Exclude unlabeled drafts. At a boundary between segments assigned to different splits, trim frames within 5 seconds on both sides. Target 64/20/16 within ±2 percentage points by frame count and report realized ratios. Timestamp-less legacy frames are backfilled from strict filename frame index, source video, and FPS; unparsable frames are train-only. |
| `[REQ-016-05]` | Build Splits synchronizes split membership to draft `dataset_splits`, verifies no segment crosses splits, and fails if different-split frames from one clip are within 10 seconds. Report per-split/per-class instance counts, sparse clips/segments, and lighting coverage gaps. |
| `[REQ-016-06]` | Preserve the existing v2 `manifest_sha256` definition exactly. Add `metadata_sha256` over canonical JSON containing configuration/class versions, camera registry hash/version, solar policy and Astral version, split parameters and realized ratios, frame provenance/review state, lighting tags, event-sidecar hashes, and coverage gaps. Freeze writes atomically and read-back verifies both digests before it can mark the dataset thesis-ready. |
| `[REQ-016-07]` | A val/test image is thesis-ready only when individually reviewed with human provenance; auto or bulk-accepted labels do not qualify. Val/test must be non-empty. Lighting gaps are report-only. |
| `[REQ-016-08]` | Frozen datasets are always verified before training, dataset evaluation, Gate evaluation, and dashboard readiness. V1 manifests require explicit legacy opt-in and can never be thesis-ready. An opt-in thesis-evaluation flag requires a frozen, verified, thesis-ready v2 dataset; default CLI behavior remains unchanged. Ignore unrelated files outside split lists. |
| `[REQ-SEC-01]` | Every annotation, review, split build, count import, and freeze endpoint is Admin-only. |

## Defaults and reporting

- Minimum sampling success: one extracted frame per selected clip. No fixed frame quota is used because clip duration and sample FPS vary.
- Segment size: 60 seconds; boundary trim: 5 seconds per side; default deterministic seed: 42.
- Split target tolerance: ±2 percentage points per split. If segment sizes prevent that target, fail with counts and the closest realized ratios.
- Condition buckets: explicit `day` / `low_light`, with optional `afternoon` subtag. Lighting/crowd coverage is report-only.
- Computed lighting hierarchy: `day` / `low_light` with `high_sun`, `low_sun`, `twilight`, or `night` subtags. Elevation thresholds (30°, 10°, -6°) are operational starting points, not thresholds validated for this camera; inspect local luma distributions as a QA flag without silently changing the solar-derived label. Keep weather as a separate explicit tag.
- Clock policy: Pi sidecars use ISO-8601 `start_utc`, `time_source` (`ntp_synced` or `unsynced`), and optional NTP offset. Existing container/filename timestamps are retained as distinct unverified sources until explicitly checked. The strict VLC filename parser interprets its timestamp in the camera timezone and is only a timestamp fallback, never a lighting classifier.
- Camera geography: `configs/camera_registry.yaml` is versioned and hashed. Its current UCSY university-centroid coordinate is provisional, not Gate A; solar candidates are computed for investigation, while authoritative lighting and coverage remain `unverified` until the camera point is surveyed/confirmed.
- Read-only inventory: `.venv/bin/python scripts/inventory_lighting.py --input-dir data/datasets/video_records --output data/reports/lighting_inventory.csv` emits one row per clip segment without decoding, extracting, or copying frames. Astral is required for solar calculation; `ffprobe` is preferred and OpenCV container properties are a fallback for duration/FPS/resolution. An absent metadata probe leaves duration unavailable unless sidecar metadata supplies it.
- Count-event classes: all six detector classes. Primary metrics are person/car/bus/truck; motorcycle/bicycle are supplementary.
- Event CSVs are stored under the active dataset's `counts/` directory, which is local-only under the project's data ignore policy.

## Acceptance evidence

Use synthetic images, metadata, and CSV input to cover metadata round-trip, split assignment/trimming/leakage rejection, CSV atomic validation, sidecar hash verification, fail-closed v1/v2 behavior, and Admin-only access. Confidential recordings and extracted frames are not test fixtures or model inputs.
