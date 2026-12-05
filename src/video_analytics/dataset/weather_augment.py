"""Deterministic, label-preserving synthetic all-weather augmentation (`[REQ-006-01]`).

Generates realistic `night`, `fog` (Koschmieder atmospheric scattering), and
`rain` / overcast training copies strictly inside the `train` split so models
trained on afternoon campus footage generalize across darkness, heavy fog/haze,
and overcast rain while preserving exact normalized YOLO bounding boxes and
zero `val`/`test` split leakage.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from video_analytics.common.paths import ProjectPaths, resolve_dataset_roots

SUPPORTED_WEATHER_CONDITIONS = ("night", "fog", "rain")


def apply_night(frame_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate low-light/night CCTV illumination via gamma darkening, cool shift, and sensor noise."""
    gamma = float(rng.uniform(2.3, 2.9))
    lut = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)],
        dtype=np.float32,
    )
    dark = cv2.LUT(frame_bgr, lut.astype(np.uint8)).astype(np.float32)
    # Slight cool night cast (blue-heavy, reduced warm daylight)
    dark[:, :, 0] *= 1.06
    dark[:, :, 1] *= 0.90
    dark[:, :, 2] *= 0.80
    noise = rng.normal(0.0, 5.5, size=dark.shape).astype(np.float32)
    return np.clip(dark + noise, 0.0, 255.0).astype(np.uint8)


def apply_fog(frame_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate heavy fog/haze via Koschmieder scattering `I_fog = I * t(y) + A * (1 - t(y))`."""
    h, w = frame_bgr.shape[:2]
    airlight = float(rng.uniform(208.0, 232.0))
    t_top = float(rng.uniform(0.26, 0.38))
    t_bot = float(rng.uniform(0.45, 0.58))
    # Horizon (top) experiences thicker fog than near foreground (bottom)
    t_grad = np.linspace(t_top, t_bot, h, dtype=np.float32).reshape(h, 1, 1)
    img_f = frame_bgr.astype(np.float32)
    fogged = img_f * t_grad + airlight * (1.0 - t_grad)
    return np.clip(fogged, 0.0, 255.0).astype(np.uint8)


def apply_overcast_rain(frame_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate overcast sky + slanted semi-transparent motion-blurred rain streaks."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= float(rng.uniform(0.58, 0.72))  # desaturated overcast cast
    hsv[:, :, 2] *= float(rng.uniform(0.72, 0.84))  # dim cloudy luminance
    overcast = cv2.cvtColor(np.clip(hsv, 0.0, 255.0).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(
        np.float32
    )

    h, w = frame_bgr.shape[:2]
    rain_layer = np.zeros((h, w), dtype=np.float32)
    n_drops = max(120, (h * w) // 450)
    ys = rng.integers(0, h, size=n_drops)
    xs = rng.integers(0, w, size=n_drops)
    rain_layer[ys, xs] = rng.uniform(140.0, 220.0, size=n_drops).astype(np.float32)

    # Slanted linear motion-blur kernel for rain streaks
    ksize = 9
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    for idx in range(ksize):
        col = min(ksize - 1, max(0, idx // 2 + 2))
        kernel[idx, col] = 1.0 / float(ksize)
    streaks = cv2.filter2D(rain_layer, -1, kernel)
    streaks_bgr = np.repeat(streaks[:, :, None], 3, axis=2)

    out = overcast * 0.94 + streaks_bgr * 0.55 + 8.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


_TRANSFORMS = {
    "night": apply_night,
    "fog": apply_fog,
    "rain": apply_overcast_rain,
}


def augment_train_split_all_weather(
    dataset_dir: Path,
    *,
    repo_root: Path | None = None,
    conditions: Sequence[str] = SUPPORTED_WEATHER_CONDITIONS,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deterministic all-weather copies strictly for `splits/train.txt` images.

    Never reads or modifies `val.txt` or `test.txt` so held-out evaluation splits remain leak-free.
    """
    ds_dir, root = resolve_dataset_roots(dataset_dir, repo_root)
    paths = ProjectPaths(root)
    use_env_paths = ds_dir == paths.active_dataset_dir or ds_dir.resolve() == paths.active_dataset_dir.resolve()
    train_manifest = paths.train_split_path if use_env_paths else (ds_dir / "splits" / "train.txt")
    images_dir = paths.dataset_images_dir if use_env_paths else (ds_dir / "images")
    labels_dir = paths.dataset_labels_dir if use_env_paths else (ds_dir / "labels")
    train_manifest.parent.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    valid_conds = [c.strip().lower() for c in conditions if c.strip().lower() in _TRANSFORMS]
    if not valid_conds:
        raise ValueError(
            f"No supported weather conditions specified; expected subset of {SUPPORTED_WEATHER_CONDITIONS}."
        )
    if not train_manifest.is_file():
        return {"source_images": 0, "generated_images": 0, "conditions": valid_conds}

    existing_lines = [
        ln.strip()
        for ln in train_manifest.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    existing_set = set(existing_lines)
    rng = np.random.default_rng(int(seed))

    source_count = 0
    generated_paths: list[str] = []

    for rel_entry in existing_lines:
        img_path = (root / rel_entry).resolve()
        if not img_path.is_file() or "_syn_" in img_path.stem:
            continue
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        source_count += 1
        src_label = labels_dir / f"{img_path.stem}.txt"

        for cond in valid_conds:
            aug_stem = f"{img_path.stem}_syn_{cond}"
            aug_img_path = images_dir / f"{aug_stem}.jpg"
            aug_lbl_path = labels_dir / f"{aug_stem}.txt"
            aug_rel = aug_img_path.relative_to(root).as_posix()

            aug_frame = _TRANSFORMS[cond](frame, rng)
            cv2.imwrite(str(aug_img_path), aug_frame)
            if src_label.is_file():
                shutil.copy2(src_label, aug_lbl_path)
            if aug_rel not in existing_set:
                generated_paths.append(aug_rel)
                existing_set.add(aug_rel)

    if generated_paths:
        merged = existing_lines + generated_paths
        train_manifest.write_text("\n".join(merged) + "\n", encoding="utf-8")

    return {
        "source_images": source_count,
        "generated_images": len(generated_paths),
        "conditions": valid_conds,
    }
