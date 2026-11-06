# UCSY Campus6 Dataset & Ground Truth Layout (`data/`)

This directory follows the leakage-free detection and multi-object tracking layout for the M.C.Sc. thesis:

```text
data/
├── raw/                                  # Gitignored source media
│   ├── video_records/
│   │   ├── 2022-05-17_pm/                # 22 unique RTSP gate clips (16:57–17:54)
│   │   └── <YYYY-MM-DD_session>/         # Additional morning/day/night/crowded sessions
│   ├── web_supplement/                   # Supplementary web images (training-only)
│   └── legacy_classification_crops/      # Archived single-object crops (not used for YOLO detection)
├── interim/
│   └── frames/<session>/                 # Extracted full frames grouped by session (gitignored)
├── datasets/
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

## Naming & Split Rules

1. **Flat Detection Format:** Every image in `data/datasets/campus6/images/` uses a provenance-preserving filename (`gateA_<YYYYMMDD>_<session>_<clip>_f<frame:06d>.jpg`) with a matching `.txt` label file in `labels/`.
2. **Leakage-Free Session Splitting:** Frames from the same recording session/clip are never split across `train`, `val`, and `test`.
3. **Web Images in `train` Only:** Any supplementary web image (`web_*.jpg`) is restricted strictly to `splits/train.txt` and excluded from `val.txt` and `test.txt`.

