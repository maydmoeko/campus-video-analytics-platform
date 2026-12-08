# UCSY Campus6 — 6-Point Dataset Health Profile

- **Generated (UTC):** `2026-12-08T07:53:41.725858+00:00`
- **Images:** `43` (`train=43`, `val=0`, `test=0`)
- **Total Annotations:** `233`

## 1. Class Counts & Imbalance

| Class ID | Class Name | Total Boxes | Share (%) | Train | Val | Test | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `0` | `person` | 9 | 3.86% | 9 | 0 | 0 | Rare (<5%) |
| `1` | `bicycle` | 0 | 0.00% | 0 | 0 | 0 | Rare (<5%) |
| `2` | `car` | 129 | 55.36% | 129 | 0 | 0 | Balanced |
| `3` | `motorcycle` | 10 | 4.29% | 10 | 0 | 0 | Rare (<5%) |
| `4` | `bus` | 85 | 36.48% | 85 | 0 | 0 | Balanced |
| `5` | `truck` | 0 | 0.00% | 0 | 0 | 0 | Rare (<5%) |

- **Max/Min Non-Zero Imbalance Ratio:** `14.33x`
- **Rare Classes Flagged:** `person, bicycle, motorcycle, truck`

## 2. Empty-Label (Background) Images

- **Empty Frames:** `0 / 43` (`0.00%`) — `train=0`, `val=0`, `test=0`

## 3. Box Size Distribution (Scaled to 640×640)

- **Small (`< 32² px²`):** `138`
- **Medium (`32²–96² px²`):** `94`
- **Large (`>= 96² px²`):** `1`

## 4. Per-Session / Batch Contributions

| Session / Batch Key | Condition Tag | Assigned Split(s) | Images | Boxes |
| :--- | :--- | :--- | ---: | ---: |
| `gateA_20220517_16h57m24sfd6b` | `day` | `train` | 43 | 233 |

## 5. Near-Duplicate & Split Leakage Check

- **Session Group Overlaps Across Splits:** `0`
- **Cross-Split Perceptual `dHash` Pairs (`Hamming <= 4`):** `0`

## 6. Out-of-Bounds & Tiny Box Audit

- **Total Annotation Warnings:** `0` (`clean`)
