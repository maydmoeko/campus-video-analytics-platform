# UCSY Campus6 — 6-Point Dataset Health Profile

- **Generated (UTC):** `2026-11-15T11:09:07.151722+00:00`
- **Images:** `33` (`train=33`, `val=0`, `test=0`)
- **Total Annotations:** `0`

## 1. Class Counts & Imbalance

| Class ID | Class Name | Total Boxes | Share (%) | Train | Val | Test | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `0` | `person` | 0 | 0.00% | 0 | 0 | 0 | Rare (<5%) |
| `1` | `bicycle` | 0 | 0.00% | 0 | 0 | 0 | Rare (<5%) |
| `2` | `car` | 0 | 0.00% | 0 | 0 | 0 | Rare (<5%) |
| `3` | `motorcycle` | 0 | 0.00% | 0 | 0 | 0 | Rare (<5%) |
| `4` | `bus` | 0 | 0.00% | 0 | 0 | 0 | Rare (<5%) |
| `5` | `truck` | 0 | 0.00% | 0 | 0 | 0 | Rare (<5%) |

- **Max/Min Non-Zero Imbalance Ratio:** `0.0x`
- **Rare Classes Flagged:** `person, bicycle, car, motorcycle, bus, truck`

## 2. Empty-Label (Background) Images

- **Empty Frames:** `33 / 33` (`100.00%`) — `train=33`, `val=0`, `test=0`

## 3. Box Size Distribution (Scaled to 640×640)

- **Small (`< 32² px²`):** `0`
- **Medium (`32²–96² px²`):** `0`
- **Large (`>= 96² px²`):** `0`

## 4. Per-Session / Batch Contributions

| Session / Batch Key | Condition Tag | Assigned Split(s) | Images | Boxes |
| :--- | :--- | :--- | ---: | ---: |
| `gateA_20220517_vlcrecord2022051716h` | `unspecified` | `train` | 33 | 0 |

## 5. Near-Duplicate & Split Leakage Check

- **Session Group Overlaps Across Splits:** `0`
- **Cross-Split Perceptual `dHash` Pairs (`Hamming <= 4`):** `0`

## 6. Out-of-Bounds & Tiny Box Audit

- **Total Annotation Warnings:** `0` (`clean`)
