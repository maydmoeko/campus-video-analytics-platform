# M1 Lighting Inventory: Research and Work-Through

**Parent plan:** [016-m1-multiclip-review-freeze-plan.md](016-m1-multiclip-review-freeze-plan.md)  
**Specification:** [SPEC-016](../specs/016-m1-multiclip-review-freeze.md)  
**Date:** 2026-12-10  
**Status:** Research completed; read-only inventory implementation added.  
**Data boundary:** Do not upload or commit recordings, extracted frames, timestamp/count sidecars, or generated inventory CSVs.

## Decision record

Use a continuous solar-elevation value as the reproducible input and a two-bucket display label with four subtags:

| Solar elevation at segment midpoint | Bucket | Subtag |
| :--- | :--- | :--- |
| `>= 30°` | `day` | `high_sun` |
| `>= 10° and < 30°` | `day` | `low_sun` |
| `>= -6° and < 10°` | `low_light` | `twilight` |
| `< -6°` | `low_light` | `night` |

Use 60-second segments to match the accepted split unit and calculate at the actual segment midpoint, including a shorter final segment. Calculate from `start_utc + midpoint_t_sec`; do not use the Pi wall clock per frame. The inventory emits both `candidate_bucket` and authoritative `lighting_bucket`. The latter remains `unverified` until capture time is trusted and the camera point is verified. `weather` is its own explicit field.

These thresholds are an operational starting policy. The `-6°` civil-twilight marker follows the U.S. Naval Observatory's geometric definition. The 10° and 30° boundaries are project choices for sun angle and shadow conditions; the literature does not validate them for this Gate A camera. Image luma and IR/grayscale behavior may flag a segment for review, but must not silently override its astronomical label. Calibrate luma thresholds from local frame distributions before setting any numeric QA rule.

## Evidence and limits

- SHIFT models time of day as a continuous domain variable based on sun altitude and illustrates discrete domain tags over an altitude range. It is synthetic driving data; its category/altitude examples are evidence for recording a continuous value, not transferable ground-truth thresholds for this camera. [SHIFT CVPR 2022 paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Sun_SHIFT_A_Synthetic_Driving_Dataset_for_Continuous_Multi-Task_Domain_Adaptation_CVPR_2022_paper.pdf)
- BDD100K annotates weather, scene, and time of day as separate image-level attributes, supporting separate weather and lighting fields. Those categories are human labels and do not supply an objective lighting threshold for this site. [BDD100K CVPR 2020 paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.pdf)
- The USNO defines civil twilight using the Sun's geometric center 6° below the horizon. It also cautions that actual illumination depends on cloud, atmosphere, and horizon conditions, so the elevation label is not a direct measurement of scene brightness. [USNO rise, set, and twilight definitions](https://aa.usno.navy.mil/faq/RST_defs)
- Astral exposes an offline observer latitude/longitude and solar elevation calculation. The inventory uses `with_refraction=False` to match the geometric convention, records the Astral version, and uses UTC-aware timestamps. [Astral 3.0 API](https://astral.readthedocs.io/en/latest/package.html)
- The current registry coordinate is the mapped UCSY university feature centroid (`17.00214, 96.09269`), not Gate A. It is explicitly provisional in config and cannot qualify lighting coverage. [UCSY map feature based on OpenStreetMap](https://mapcarta.com/W447046964)
- The raw archive's VLC-style filenames contain local-looking date/time strings. Parsing those is only a timestamp fallback (`time_source=filename`); the string never determines lighting. The timezone assumption is `Asia/Yangon` and must be checked against camera OSD/operator records.

The time-of-day classifier write-up supplied by the user reports annotator disagreement on subjective dawn/dusk labels. That supports the motivation for numeric solar elevation, but it is a practitioner write-up, not a peer-reviewed validation study. The new inventory does not infer actual illumination, cloud cover, weather, or shadows from solar elevation.

## Clock and location contract

New Raspberry Pi clips should have `<clip>.meta.json` with `clip_id`, `camera_id`, ISO-8601 UTC `start_utc`, `time_source` (`ntp_synced` or `unsynced`), optional `ntp_offset_ms`, `native_fps`, `resolution`, and `recorder_version`. Check NTP synchronization when recording begins. A missing sidecar or `unsynced` source cannot count toward lighting coverage. For legacy recordings, the inventory may use container `creation_time` or a strict filename timestamp as a candidate, but marks it unverified until an operator confirms it.

`configs/camera_registry.yaml` maps camera IDs to timezone and coordinates. Registry version/hash and the solar policy are included in `metadata_sha256`; Astral version and method are recorded in the inventory output. Replace the provisional centroid with a surveyed Gate A point and set `coordinates_verified: true` only after confirmation.

## Implementation delivered

- `configs/camera_registry.yaml`: versioned Gate A registry entry. Current coordinates are explicitly provisional and do not pass coverage eligibility.
- `scripts/inventory_lighting.py`: deterministic CSV output, one row per 60-second clip segment; reads sidecars and metadata only. It invokes `ffprobe` with metadata-only fields if installed and never asks for decoded frames. When duration is unavailable, it reports no segment rows for that clip.
- `pyproject.toml`: adds Astral as the offline solar-position dependency.
- `SPEC-016` and the parent plan now distinguish candidate lighting from verified coverage, keep weather separate, and add camera-registry/policy provenance to the companion digest.
- `curation.py`: companion metadata includes the camera registry digest, solar policy version/parameters, and optional per-frame solar/time/weather provenance.

Run from the repository root after installing project dependencies and `ffprobe`:

```bash
.venv/bin/python scripts/inventory_lighting.py \
  --input-dir data/datasets/video_records \
  --registry configs/camera_registry.yaml \
  --output data/reports/lighting_inventory.csv
```

The CSV is a local derived artifact because paths and capture times link back to Confidential footage. Do not commit it. The script does not run until Astral and PyYAML are installed; `ffprobe` is preferred to obtain duration and container metadata, with OpenCV container properties as a fallback. Existing capture sidecars can supply duration without either probe.

## Current profile implications

The supplied Campus6 profile has 43 labeled frames / 233 boxes from one Gate A clip, all in train; val/test are empty. Its explicit batch/session `condition: day` remains an operator/session tag and is not overwritten by segment solar tags. The profile also reports no truck, bicycle, or empty-label examples, and only 9 person instances. Lighting inventory does not address those sample-size gaps. Per-bucket test metrics remain descriptive or unavailable until reviewed examples exist in val/test; no minimum count is claimed without an explicit study design.

The clip/session leakage warning must continue to use the accepted `clip_id#segment_id` split group for temporal segment splits, while reporting distinct clips separately. The current profile will still have no thesis evaluation split until more labeled segments are sampled, independently of the lighting inventory.

## Execution record

- Repository inventory confirmed the current `configs/counting_lines.yaml` camera entry has no coordinates.
- Existing sampler metadata already records `source_video`, `frame_index`, `t_sec`, and `native_fps`; the inventory uses the same 60-second segment unit.
- The user's plain `python` resolved to global Python 3.15 without PyYAML. The project `.venv` is Python 3.13 and already had PyYAML/OpenCV; Astral was missing. Installed the editable project into `.venv` with `uv pip install --python .venv/bin/python -e .`, which resolved Astral 3.2, then ran the inventory using `.venv/bin/python`. No `ffprobe` was installed, so OpenCV container properties supplied duration/FPS/resolution. The inventory generated 32 segment rows for 22 clips; all 32 are unverified because timestamps came from filenames and registry coordinates remain a campus centroid. Candidate subtags were 24 `low_sun` and 8 `twilight`. Source video content was not decoded; the script called no frame-read APIs.
- Static syntax parsing and diff checks are recorded in the parent task's final response; no test suite was added or run.
- No Trellis `/pb-*` skill or CLI namespace was available in this session, so `/pb-plan` was followed as a document structure rather than executed as a tool.

## Follow-up checklist

1. Survey Gate A camera coordinates; update the registry source and verified flag.
2. Confirm old archive timestamp semantics against OSD or operator records. Keep any not-confirmed timestamp unverified.
3. Install project dependencies and `ffprobe`, then run the inventory locally. Review the 22 clip rows/segments and actual candidate elevations.
4. Compare segment-level luma/IR flags against candidate buckets using local frames; define an explicit QA threshold only after seeing the distributions.
5. Reconcile inventory tags into the sampled-frame provenance at sampling time, and verify unknown metadata keys survive annotation save/reload.
6. Collect real low-light footage if available. If not, retain a reportable `coverage_gaps` entry and state the limitation in the thesis.
