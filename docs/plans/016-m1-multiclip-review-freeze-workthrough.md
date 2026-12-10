# M1 Multi-Clip Review and Freeze: Implementation Work-Through

**Plan:** [016-m1-multiclip-review-freeze-plan.md](016-m1-multiclip-review-freeze-plan.md)  
**Specification:** [SPEC-016](../specs/016-m1-multiclip-review-freeze.md)  
**State:** Implementation changes are in the working tree; database migration remains unapplied.

## Work sequence

1. **Record sampling provenance**
   - Sampling stores a stable clip ID, source path, frame index, timestamp, FPS values, explicit lighting bucket, and optional afternoon tag.
   - OpenCV presentation timestamps are used when available and compared with frame-index-derived time; discrepancies are recorded as warnings.
   - Existing per-frame metadata is merged during annotation saves so unknown fields survive.

2. **Build segment-aware splits**
   - Timestamp-less legacy frames are backfilled only when strict frame-index parsing, source path, and native FPS are available; otherwise they stay train-only.
   - Timestamped frames are grouped as `clip_id#segment_id` using 60-second segments and a deterministic seed.
   - A clip with at least three labeled segments gets a segment reserved for each split. At split-changing boundaries, frames within five seconds on either side are buffered out.
   - The build checks the 10-second cross-split gap and ±2 percentage-point split-ratio tolerance, then reports realized ratios, class coverage, lighting gaps, sparse clips, buffer counts, and clip coverage.
   - The generated splits are synchronized to draft `dataset_splits`, using segment-specific database session keys where applicable.

3. **Separate individual review from bulk acceptance**
   - Canvas saves and individual Accept record `label_source=human` and `reviewed=true`.
   - Accept All records `bulk_accepted`; it does not make a validation or test frame thesis-ready. Bulk-accepted frames remain available for later individual review.

4. **Import manual crossing events without an entry UI**
   - The Admin-only API validates an entire CSV before atomically replacing that clip’s local-only sidecar.
   - The read-only dashboard shows imported event totals and sidecar digests. No playback or event-entry interface was added.
   - The event schema supports all six detector classes and validates clip IDs, timestamps, line IDs, classes, and directions.

5. **Harden dataset freezing and use**
   - The existing v2 `manifest_sha256` definition is preserved.
   - Freeze adds a canonical `metadata_sha256` companion covering split parameters and ratios, frame provenance/review state, condition tags, count-sidecar hashes, and configuration/class data.
   - Freeze writes atomically, reads the manifest back, and verifies it before exposing thesis readiness. Verification rejects missing/malformed hashes and mismatches; v1 requires explicit legacy opt-in and cannot be thesis-ready.
   - Frozen datasets are verified in training, dataset evaluation, Gate evaluation, and dashboard readiness. The thesis-evaluation CLI option requires a verified, thesis-ready frozen v2 dataset.

6. **Restrict dashboard access to Admin**
   - Runtime authorization, user provisioning, and dashboard routes now accept only the Admin role.
   - Alembic migration `0006_admin_only_role.py` removes other role rows and disables affected accounts pending explicit Admin reactivation.

## Main files

- `src/video_analytics/dataset/annotator.py`
- `src/video_analytics/dataset/curation.py`
- `src/video_analytics/dataset/count_events.py`
- `src/video_analytics/dashboard/blueprints/data_studio.py`
- `src/video_analytics/dashboard/services/dataset_service.py`
- `src/video_analytics/dashboard/static/js/annotator.js`
- `src/video_analytics/dashboard/templates/data_studio/annotate.html`
- `src/video_analytics/dashboard/templates/data_studio/dataset.html`
- `src/video_analytics/training/runner.py`
- `src/video_analytics/evaluation/runner.py`
- `src/video_analytics/evaluation/gate_runner.py`
- `migrations/versions/0006_admin_only_role.py`
- `.gitignore` (local count sidecars, freeze manifests, and snapshots)

## Checks and remaining action

- Python syntax parsing passed for the modified Python modules.
- `node --check` passed for `annotator.js`.
- `git diff --check` passed.
- Tests were not added or run.
- Applying the Admin-only database migration is still pending because Alembic is unavailable in the current environment. The untracked confidential video archive was left untouched.
