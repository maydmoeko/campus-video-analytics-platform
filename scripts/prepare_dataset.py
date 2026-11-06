"""Dataset preparation utility for the UCSY Campus6 dataset.

Supports:
1. Grouping frames by recording session or video clip so near-identical consecutive frames
   never leak across `train`, `val`, and `test` splits (Slide 27 & Slide 34).
2. Restricting supplementary `web_*` images strictly to `splits/train.txt`.
3. Writing deterministic `splits/train.txt`, `splits/val.txt`, and `splits/test.txt` manifests
   according to the 64% / 20% / 16% target ratios (1,920 / 600 / 480 at 3,000 images).
"""

from collections import defaultdict
from pathlib import Path
import re
from typing import Dict, Iterable, List, Sequence, Tuple

CLIP_OR_SESSION_PATTERN = re.compile(r"^(?P<prefix>[A-Za-z0-9]+_[0-9]{8}_[A-Za-z0-9]+)")


def extract_group_key(image_path: str) -> str:
    """Extract the session/clip group key from a frame path or filename.

    Examples:
        `data/datasets/campus6/images/gateA_20220517_clip01_f000001.jpg` -> `gateA_20220517_clip01`
        `data/datasets/campus6/images/web_bicycle_0001.jpg` -> `web`
    """
    stem = Path(image_path).stem
    if stem.startswith("web_"):
        return "web"
    match = CLIP_OR_SESSION_PATTERN.match(stem)
    if match:
        return match.group("prefix")
    parts = stem.split("_f")
    return parts[0] if len(parts) > 1 else stem


def assign_splits_by_group(
    image_paths: Sequence[str],
    ratios: Tuple[float, float, float] = (0.64, 0.20, 0.16),
) -> Dict[str, List[str]]:
    """Assign frame paths to `train`, `val`, and `test` without session/clip leakage.

    - All `web_*` images are placed exclusively in `train`.
    - Non-web groups (sessions/clips) are sorted chronologically and partitioned into
      contiguous `train`, `val`, and `test` blocks so no clip spans multiple splits.
    """
    train_ratio, val_ratio, _ = ratios
    groups: Dict[str, List[str]] = defaultdict(list)
    web_images: List[str] = []

    for path in sorted(image_paths):
        key = extract_group_key(path)
        if key == "web":
            web_images.append(path)
        else:
            groups[key].append(path)

    sorted_keys = sorted(groups.keys())
    n_groups = len(sorted_keys)

    splits: Dict[str, List[str]] = {"train": list(web_images), "val": [], "test": []}
    if n_groups == 0:
        return splits

    if n_groups == 1:
        splits["train"].extend(groups[sorted_keys[0]])
        return splits

    if n_groups == 2:
        splits["train"].extend(groups[sorted_keys[0]])
        splits["val"].extend(groups[sorted_keys[1]])
        return splits

    # Partition >= 3 chronological groups into train, val, and test (at least 1 group in val & test)
    n_test = max(1, round(n_groups * (1.0 - train_ratio - val_ratio)))
    n_val = max(1, round(n_groups * val_ratio))
    n_train = max(1, n_groups - n_val - n_test)
    while n_train + n_val + n_test > n_groups:
        if n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            n_test -= 1

    for idx, key in enumerate(sorted_keys):
        if idx < n_train:
            splits["train"].extend(groups[key])
        elif idx < n_train + n_val:
            splits["val"].extend(groups[key])
        else:
            splits["test"].extend(groups[key])

    return splits


def write_split_manifests(
    dataset_dir: Path,
    splits: Dict[str, Iterable[str]],
) -> None:
    """Write `splits/train.txt`, `splits/val.txt`, and `splits/test.txt` under `dataset_dir`."""
    splits_dir = dataset_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        lines = [line.strip() for line in splits.get(split_name, []) if line.strip()]
        out_path = splits_dir / f"{split_name}.txt"
        content = "\n".join(lines) + ("\n" if lines else "")
        out_path.write_text(content, encoding="utf-8")

