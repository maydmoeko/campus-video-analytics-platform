# Implementation Plan: M1 Multi-Clip Review and Dataset Freeze

- **Author / Developer:** MayD (`git config user.name`)
- **Date:** 2026-12-10
- **Ticket / Requirement ID:** SPEC-016 (proposed)
- **Requested AI Tool:** Grok 4.7 High (not available in this Codex session; no Grok execution is claimed)
- **AI Boundary Tier:** Tier 2, provisionally; human review required
- **Cost Class:** L, as reported in the supplied Grok Build Response; Trellis classification could not be independently run
- **Data Classification:** Code and synthetic fixtures: Internal. Campus gate recordings and extracted frames: Confidential; local disk only.
- **Cross-model reviewer:** Claude Opus 4.8, as reported in the supplied response; availability not verified
- **Human approver:** MayD, resolved from local `git config user.name`
- **State:** APPROVED — implementation authorized by the user on 2026-12-10

> [!IMPORTANT]
> Implementation is authorized on the current working branch `feat/second-seminar-core`. Keep the untracked `data/datasets/video_records.zip` untouched. One sampled frame is the minimum success condition per selected clip; clip/condition totals and sparse segments are reported for operator awareness.

## 1. Objective and acceptance criteria

Expand the Campus6 labeled set beyond the reported 43 Gate A frames / 233 boxes using multi-clip samples, preserve clip/segment provenance, support interactive box annotation and review, import validated manual crossing events from clip-level CSV sidecars, build the 64/20/16 split (target ±2%) and synchronize `dataset_splits`, then freeze a reproducible v2 manifest. Lighting-condition coverage is reported as a metric with `coverage_gaps`, not a freeze blocker.

1. Batch Clips retains source `clip_id`; condition tags are explicit metadata (`day` / `low_light`, with `afternoon` as a sub-tag). Coverage gaps, traffic/crowd coverage, and clip-group counts are reported, not hard freeze gates.
   - Lighting inventory refinement: for each 60-second segment, calculate candidate solar elevation at its midpoint from `start_utc + midpoint_t_sec` using Astral and a versioned camera registry. Bucket as day (`>=10°`, high_sun `>=30°`, otherwise low_sun) or low_light (`-6°.. <10°` twilight, below `-6°` night). This is a reproducible proxy, not a measurement of cloud/shadow illumination; weather stays separate and image luma is QA only. Untrusted time or unverified coordinates produce `lighting_bucket=unverified`; candidate bucket is retained for review. Coverage remains report-only.
2. All annotation and review mutations, including single-frame Accept and Accept All, are Admin-only. Canvas edits and individual review persist human provenance and reviewed state for labeled and intentionally empty frames. Bulk acceptance retains distinct `bulk_accepted` provenance and cannot make val/test frames eligible for thesis evaluation.
3. Sampling metadata persists explicit `frame_index`, `t_sec`, `source_video`, and FPS. `t_sec` is sampled from `CAP_PROP_POS_MSEC` where usable; discrepancies against `frame_index / native_fps` are warned and recorded.
4. Split assignment uses `split_group = clip_id + segment_id`, where `segment_id = floor(t_sec / 60)` by default. Segments stay intact; each clip with at least three segments appears in train, val, and test. At a boundary between different splits, trim 5 seconds from each side. Require a deterministic seed; target 64/20/16 within ±2% by frame count and record actual ratios and parameters in the manifest. Warn when a clip has fewer than 10 segments or class coverage is missing. Timestamp-less legacy frames are backfilled using strict filename parsing plus `source_video` and FPS; only unparseable frames fall back to `legacy` train-only.
5. Build Splits excludes unlabeled drafts, synchronizes split membership/counts with `dataset_splits`, and fails closed if a segment crosses splits or frames from different splits in the same clip violate the 10-second boundary gap.
6. Manual GT is a clip-level CSV event sidecar (`clip_id`, `t_sec`, `line_id`, `class`, `direction`). Import validates the entire CSV and rejects it atomically on any invalid row. Accepted events can be audited, and the dashboard shows imported counts read-only. Primary metrics are person/car/bus/truck; motorcycle/bicycle are supplementary. Freeze records the sidecar hash.
7. Keep the existing v2 `manifest_sha256` definition unchanged. Freeze writes atomically, reads back, and verifies the v2 manifest plus a companion `metadata_sha256`; only then can `thesis_eval_ready=True`. Segment/split invariants are freeze gates; lighting coverage gaps are report-only.
8. Preserve the existing v2 `manifest_sha256` algorithm exactly: normalized `data.yaml` plus sorted split-listed image/label paths, their file hashes, and split assignment. Add separate `metadata_sha256` over canonical sorted JSON containing schema/config/class versions, split parameters and realized ratios, frame provenance/review state, `split_group`, lighting buckets, event-sidecar hashes, and `coverage_gaps`. Keep the companion digest outside the v2 digest input.
9. Freeze writes via temporary file + atomic replace, reads the file back, and calls the verifier before it can return `thesis_eval_ready=True`; remove the invalid newly written manifest if read-back verification fails. Any present `metadata_sha256` is verified; its absence marks a legacy manifest and cannot be thesis-ready. Frozen datasets are always verified before training, dataset evaluation, Gate evaluation, or dashboard readiness. V1 requires an explicit `--allow-legacy-v1` opt-in and can never be thesis-ready. Add an opt-in thesis-evaluation flag that requires a frozen, verified, thesis-ready dataset; keep existing CLI defaults unchanged. Do not reject unrelated files absent from split lists.
10. Keep real videos, frames, and derived sidecar data local unless classification review explicitly approves another handling path; tests use synthetic images, metadata, and CSVs.

## 2. AI boundary and risk classification

- Tier 2 is provisional because this changes annotation and freeze business rules, API behavior, dataset integrity, and authorization checks. The supplied Trellis output reports Tier 2 / Cost L, but `trellis_budget`, `trellis_classify`, and `trellis_route_model` were not available in this session.
- No video, extracted frame, credential, or real annotation content should be sent to a model or committed. Inspect local source inventory and metadata only as needed; keep real data on this machine.
- Human review is required before production edits. The requested writer/reviewer models could not be selected or verified in this session.

## 3. Proposed file changes

| File | Action | Planned change |
| :--- | :--- | :--- |
| `docs/specs/016-m1-multiclip-review-freeze.md` | NEW | Normative requirements, conditions, provenance, permissions, freeze invariants, rollback, and acceptance evidence. |
| `src/video_analytics/dataset/annotator.py` | MODIFY | Persist explicit frame index, presentation timestamp, clip provenance, and sampling metadata; preserve unknown metadata keys on save. |
| `src/video_analytics/dataset/curation.py` | MODIFY | Assign deterministic clip+segment groups, apply boundary trimming, report coverage gaps/class counts/actual ratios, validate split integrity, and build/verify the expanded canonical v2 manifest atomically. |
| `src/video_analytics/dataset/count_events.py` | NEW | Parse and atomically validate clip-level event CSV sidecars; expose audit summaries and sidecar hashes. |
| `configs/camera_registry.yaml` | NEW | Versioned camera ID, timezone, coordinates, provenance, and coordinate-verification state for solar calculations. Current campus-centroid coordinates are provisional pending Gate A survey. |
| `scripts/inventory_lighting.py` | NEW | Read-only clip/segment inventory; reads sidecars and container metadata but does not decode, extract, or copy video frames. Emits source time, duration, candidate/verified sun-elevation bucket, and coverage eligibility. |
| `pyproject.toml` | MODIFY | Add pinned-major Astral dependency for offline deterministic sun elevation. |
| `src/video_analytics/dashboard/blueprints/data_studio.py` | MODIFY | Add authorized CSV import endpoint and read-only event-count summary; do not add count-entry controls to `/annotate`. |
| `src/video_analytics/dashboard/templates/data_studio/annotate.html` | MODIFY if needed | Only expose existing provenance/review status; no event-entry UI. |
| `src/video_analytics/dashboard/static/js/annotator.js` | MODIFY if needed | Preserve newly added frame provenance metadata during save/review; no event-entry UI. |
| `src/video_analytics/dashboard/services/dataset_service.py` | MODIFY | Include imported sidecar hashes; expose readiness only after verifier success. |
| `src/video_analytics/training/runner.py` | MODIFY | Always verify frozen datasets; add an opt-in thesis-evaluation flag requiring a frozen, verified, thesis-ready v2 dataset; preserve existing defaults and explicit legacy-v1 opt-in behavior. |
| `src/video_analytics/evaluation/runner.py` | MODIFY | Always verify frozen datasets before evaluation; fail if the manifest is absent; add an opt-in thesis-evaluation flag while preserving existing defaults. |
| `src/video_analytics/evaluation/gate_runner.py` | MODIFY | Verify v2 plus companion digest before Gate evaluation; legacy-v1 can never satisfy thesis readiness. |
| `tests/unit/test_spec016_m1_batch_freeze.py` | NEW | Synthetic unit coverage for sampling metadata, segment assignment, trimming, class/coverage reports, and freeze invariants. |
| `tests/integration/test_spec016_m1_annotate_e2e.py` | NEW | Synthetic metadata round-trip, CSV import rejection/acceptance, read-only summaries, split sync, permissions, and freeze lifecycle. |

No database migration is planned for frame metadata or event CSV sidecars; verify metadata round-trip behavior with synthetic save/reload tests. Any exception found during design review triggers a SPEC-016 revision before coding.

## 4. Verification plan

Write failing `[REQ-016-*]` tests first after approval; keep all fixtures synthetic.

- `[REQ-016-01]` Unit: compute segment-midpoint sun elevation from UTC start time and registry coordinates; assert the `day` / `low_light` and four-subtag boundaries, keep untrusted time/provisional coordinates unverified, preserve weather separately, and report `coverage_gaps` without blocking freeze.
- `[REQ-016-02]` Integration: save edited boxes and intentional zero-box frames as `human` and `reviewed=True`; Accept / Accept All persists review state.
- `[REQ-016-03]` Integration: clip-level event CSV sidecar imports atomically, rejects invalid rows, persists accepted events, produces an audit summary, and contributes its hash to the freeze manifest.
- `[REQ-016-04]` Unit + integration: 60-second clip segments stay intact, different-split boundaries have 5+5-second trimming, target ratios are within ±2% or fail with a clear reason, unparseable legacy frames remain train-only, and `dataset_splits` matches Build Splits.
- `[REQ-016-05]` Unit: preserve the existing v2 `manifest_sha256` definition; freeze atomically writes and read-back verifies the manifest plus companion `metadata_sha256`; only non-empty, individually reviewed val/test splits and valid segment/split invariants can produce `thesis_eval_ready=True`. Condition coverage is report-only.
- `[REQ-SEC-01]` Integration: non-admin save, single Accept, Accept All, Build Splits, and Freeze are denied.
- `[REQ-SEC-02]` Unit: auto-labeled or unreviewed val/test frames cannot pass freeze.
- `[REQ-016-06]` Unit + integration: preserve v2 digest stability and verify the companion `metadata_sha256`; reject malformed/missing v2 digest, missing companion digest for thesis readiness, companion mismatch, tampering of split-listed files, and failed read-back. Do not reject unrelated files absent from split lists. Legacy v1 requires explicit opt-in and is never thesis-ready.
- `[REQ-016-07]` Integration: training, dataset evaluation, Gate evaluation, and dashboard readiness all reject unverified or legacy v1 manifests.
- Regression: run the targeted SPEC-015 annotation/curation suite and project check command after implementation; do not weaken existing tests or accessibility/security invariants.

## 5. Open questions and human critique

- Confirm locally whether day and low-light sources are available; missing coverage is reported as a gap, not a freeze blocker. Do not inspect video/frame contents remotely or infer lighting from filenames.
- Replace the provisional UCSY campus-centroid coordinate in `configs/camera_registry.yaml` with a surveyed Gate A camera coordinate and set `coordinates_verified: true` before a computed bucket counts toward coverage. Validate Pi timestamp sidecars and compare the legacy filename timestamps with local OSD/operator records; do not promote inferred values automatically.
- The `10°` and `30°` day subdivisions are project policy thresholds, not literature-derived ground-truth lighting boundaries. The `-6°` civil-twilight boundary follows the USNO convention. Keep luma/IR-mode checks as review flags and calibrate from local frames; keep weather distinct.
- Sampling/inventory must retain `time_source`; Pi `ntp_synced` sidecars can qualify after validating NTP state, while old `container` / `filename` starts remain unverified until operator confirmation. Include registry hash/version, solar policy, and Astral version in `metadata_sha256`.
- Set a sampling minimum based on actual clip duration and chosen sample FPS; report progress honestly against the proposal's 3,000-image target.
- Decide event CSV classification and Git policy. Recommended default: Confidential/local-only because event timestamps and counts link back to Confidential recordings; record sidecar hashes in the manifest.
- Admin-only policy is decided for every annotation/review/build/freeze mutation, including Accept and Accept All. Verify role guards at each endpoint; keep `bulk_accepted` provenance distinct and ineligible for val/test thesis readiness.
- Document the proposal's SQLite reference versus the project's PostgreSQL implementation as a thesis deviation.
- The code review confirms `manifest_sha256` and `manifest_hash_version` are already canonical names. Current v2 hashing includes normalized `data.yaml` and split-listed image/label paths plus image/label hashes. It excludes review/provenance state, segment/split parameters, event sidecars, and extra unlisted files; freeze does not read back the write. Training and Gate evaluation call the verifier; dataset evaluation currently skips it if a frozen dataset has a missing manifest and `--verify-manifest` is absent. The verifier accepts v1 today. Freeze does not read back. M1 keeps the v2 algorithm stable, adds/verifies a companion metadata digest, makes frozen checks unconditional, and gates thesis runs explicitly.
- The plan follows `/pb-plan`. Required Trellis budget/classify/model-route/knowledge/pipeline calls are unavailable. The `/pb-plan` deep path calls for a full spec and trade-off review for Class L work; finalize SPEC-016 and resolve remaining open points through the repository's `/pb-spec` and `/grill-me` workflow before implementation.

## 6. Rollback and recovery

Before the first thesis freeze, make a local backup of the current Campus6 labels, split files, and metadata. Keep new frames additive. If split output is wrong, rebuild from labels before freezing. Do not edit a frozen manifest hash by hand; preserve a bad snapshot for audit and create a corrected draft/snapshot. Keep source videos and extracted frames local and untracked.

## 7. Approval

- [x] **MayD approves implementation** by requesting continuation of this plan.
- [x] Event CSVs are local-only under the dataset directory because they link timestamps to Confidential recordings.
- [ ] Cross-model reviewer and requested writer model availability are confirmed or explicitly revised.

**Next step after approval:** finalize SPEC-016, then use `/pb-test-writer` to add failing requirement tests before implementation.
