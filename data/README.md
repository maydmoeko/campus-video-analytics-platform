# UCSY Campus6 Dataset & Ground Truth Layout (`data/`)

This directory follows the leakage-free detection and multi-object tracking layout for the M.C.Sc. thesis:

```text
data/
├── raw/                                  # Gitignored local upload & staging media
│   ├── video_records/                    # Optional legacy raw video location (also scanned)
│   ├── uploads/                          # Dashboard-uploaded MP4/MOV/MKV clips
│   ├── web_supplement/                   # Supplementary web images (training-only)
│   └── legacy_classification_crops/      # Archived single-object crops (not used for YOLO detection)
├── interim/
│   └── frames/<session>/                 # Extracted full frames grouped by session (gitignored)
├── datasets/
│   ├── video_records/
│   │   ├── 2022-05-17_pm/                # 22 unique RTSP gate clips (16:57–17:54)
│   │   └── <YYYY-MM-DD_session>/         # Additional morning/day/night/crowded sessions
│   └── campus6/
│       ├── images/                       # Flat full-frame images (gitignored)
│       ├── labels/                       # Flat YOLO .txt labels matching image basenames (gitignored)
│       ├── splits/
│       │   ├── train.txt                 # 64% target (1,920 images) — committed
│       │   ├── val.txt                   # 20% target (600 images) — committed
│       │   └── test.txt                  # 16% target (480 images) — committed
│       └── data.yaml                     # COCO-aligned 6-class manifest — committed
└── tracking_gt/
    └── <clip>/gt/gt.txt                  # MOTChallenge format ground truth for MOTA / IDF1 (E2)
```

> **Env-Driven Overrides (`[REQ-013-01]`):** Every directory and split manifest above can be overridden repo-relatively via `CVA_DATA_DIR`, `CVA_RAW_VIDEOS_DIR(S)`, `CVA_ACTIVE_DATASET_DIR`, `CVA_TRAIN_SPLIT_PATH`, `CVA_VAL_SPLIT_PATH`, `CVA_TEST_SPLIT_PATH`, and `CVA_DATASET_YAML` in `.env` (documented in `docs/reference/configuration.md`).

## Naming & Split Rules

1. **Flat Detection Format:** Every image in `data/datasets/campus6/images/` uses a provenance-preserving filename (`gateA_<YYYYMMDD>_<session>_<clip>_f<frame:06d>.jpg`) with a matching `.txt` label file in `labels/`.
2. **Leakage-Free Session Splitting:** Frames from the same recording session/clip are never split across `train`, `val`, and `test`.
3. **Web Images in `train` Only:** Any supplementary web image (`web_*.jpg`) is restricted strictly to `splits/train.txt` and excluded from `val.txt` and `test.txt`.

## Menus to Reference (Annotation & Curation Workflow)

| Area | Use it for | Thesis link | Priority |
| :--- | :--- | :--- | :--- |
| **Upload** (Images, Videos, Annotations) | Upload extracted frames with provenance filenames, or pre-labelled YOLO annotations | Dataset collection chapter | Core |
| **Dataset batches, classes, tags** | Use one batch per recording session or time block. Fix the class order here. Tag images with time of day and crowding. | Leakage-free split; per-condition results in E1 | Core |
| **Annotate** | Draw boxes. Annotation history and Label Assist (AI labeling) are listed. | Annotation protocol | Core |
| **Annotation Insights** | Labeling counts and effort | Methodology (annotation effort) | Useful |
| **Dataset Analytics** (Health Check) | Class balance, image sizes, box distribution | Dataset statistics chapter | Core |
| **Dataset Versions** (preprocess, augment) | Freeze a version; resize 640 | Reproducibility | Core, with caution |
| **Download a Dataset** | Export in YOLOv8 format | Feeds your local training | Core |
| **Train / Models** | View training results, view trained models and evaluate trained models. | Only as a cloud baseline. Train on your GTX 1080 (`FP32`) for the main E1 runs. | Optional |

## Three Cautions

1. **Splits:** Exported dataset versions assign `train`/`valid`/`test` — never trust a random split. Group by recording batches or time blocks (`web_*` strictly in `train`) via `prepare_dataset.py ingest-export` or `prepare_dataset.py split`.
2. **Class order:** Always inspect the exported `data.yaml` and remap alphabetized IDs back to the canonical COCO-aligned Campus6 order: `{0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}`.
3. **Reproducibility:** Record the frozen annotation project name, version number, and preprocessing settings in the **Frozen Dataset Version Registry** below.

## Using Dataset Analytics Like a Data Profile (6-Point Health Check)

Screenshot the annotation platform's **Dataset Analytics** page for the thesis, then ingest and audit the exported YOLOv8 labels locally:

```powershell
# 1. Ingest YOLOv8 export, strip .rf.<hash>, remap class IDs to 0..5, rebuild session splits, and log version
python scripts/prepare_dataset.py ingest-export `
  --export-dir data/raw/roboflow_export_v1 `
  --project-name ucsy-campus6-gateA `
  --dataset-version v1 `
  --preprocess "Auto-Orient + Resize 640x640"

# 2. Run the single-pass 6-Point Dataset Health Check (writes profile_report.json + profile_report.md)
python scripts/prepare_dataset.py profile
```

The profiler checks all six thesis criteria on the exported labels:
1. **Class counts and imbalance:** Flags rare classes (`< 5%` share — typically `bicycle` and `motorcycle`) and reports max/min ratio.
2. **Empty-label images:** Counts background frames with zero objects overall and per split.
3. **Box size distribution:** Buckets annotations at `640×640` into COCO `small (< 32²)`, `medium (32²–96²)`, and `large (>= 96²)`.
4. **Per-session counts:** Reports how many images and objects each recording session or time block contributes along with condition tags (`day`, `night`, `crowded`).
5. **Near-duplicate frames:** Audits both session-group split overlaps and 64-bit grayscale `dHash` perceptual near-duplicates (`Hamming <= 4`) across `train`, `val`, and `test`.
6. **Out-of-bounds or tiny boxes:** Flags coordinates outside `[0, 1]` or boxes smaller than `4 px` at `640×640`.

## Frozen Dataset Version Registry

| Project Name | Version | Preprocess / Resize | Images | Boxes | Exported (UTC) |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `ucsy-campus6-gateA` | `v0-bootstrap` | Auto-Orient + Resize 640x640 (Pending full annotation) | 0 | 0 | `2026-11-12` |


