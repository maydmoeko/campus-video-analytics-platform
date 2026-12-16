"""YAML-Driven IEEE-ICCA 2027 Experiment Matrix Runner (E1-E4) (`[REQ-018-05]`, `[REQ-018.1-04]`).

Reads `experiments/E1_model_scale/config.yaml`, `E2_tracking/config.yaml`,
`E3_counting/config.yaml`, and `E4_realtime/config.yaml` so every paper experiment,
COCO-vs-finetuned comparison, multi-clip suite, counting-line ablation
(`centroid` vs `bottom_center` + hysteresis), optional synthetic low-light stress test,
and `.csv`/`.tex` bundle export runs reproducibly from canonical YAML specs.

Defaults to `--dry-run` (prints the exact execution plan and CLI commands).
Pass `--execute` to validate prerequisites strictly and run the planned evaluations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from video_analytics.common.paths import get_repo_root
from video_analytics.detection.photometric import validate_synthetic_low_light_gamma

_EXPERIMENT_CONFIG_FILES: dict[str, str] = {
    "E1": "experiments/E1_model_scale/config.yaml",
    "E2": "experiments/E2_tracking/config.yaml",
    "E3": "experiments/E3_counting/config.yaml",
    "E4": "experiments/E4_realtime/config.yaml",
}


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("experiment"), dict):
        return dict(raw["experiment"])
    return dict(raw) if isinstance(raw, dict) else {}


def _normalize_list_arg(
    single: str | None,
    many: Sequence[str] | None,
    *,
    deduplicate: bool = True,
) -> list[str]:
    out: list[str] = []
    for raw in [*(list(many) if many else []), *([single] if single else [])]:
        for tok in str(raw).split(","):
            cleaned = tok.strip()
            if not cleaned:
                continue
            if not deduplicate or cleaned not in out:
                out.append(cleaned)
    return out


def _resolve_existing_path(root: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def _pair_sidecars_with_clips(
    *,
    clips: list[str],
    sidecars: list[str],
    root: Path,
    kind: str,
    strict: bool,
) -> list[str | None]:
    """Match MOT 1.1 GT files or count CSV sidecars 1-to-1 with `clips` (supporting directory stem auto-match)."""
    if not clips:
        return [sidecars[0] if sidecars else None]
    if not sidecars:
        return [None for _ in clips]
    if len(sidecars) == len(clips):
        return list(sidecars)
    if len(sidecars) == 1:
        single_abs = _resolve_existing_path(root, sidecars[0])
        if single_abs.is_dir():
            matched: list[str | None] = []
            for clip_rel in clips:
                stem = Path(clip_rel).stem
                if kind == "mot":
                    candidates = [
                        single_abs / stem / "gt" / "gt.txt",
                        single_abs / f"{stem}.txt",
                    ]
                    if len(clips) == 1:
                        candidates.extend(
                            [
                                single_abs / "gt" / "gt.txt",
                                single_abs / "gt.txt",
                            ]
                        )
                else:
                    candidates = [single_abs / f"{stem}.csv"]
                found = next((str(c) for c in candidates if c.is_file()), None)
                if found is None and strict:
                    raise ValueError(
                        f"Missing {kind} sidecar for clip {clip_rel!r} inside directory {sidecars[0]!r}."
                    )
                matched.append(found)
            return matched
        if len(clips) > 1:
            raise ValueError(
                f"Refusing to reuse single {kind} file {sidecars[0]!r} across {len(clips)} distinct clips: "
                "provide a directory for stem auto-matching or 1 sidecar file per --clip-ref."
            )
        return [sidecars[0]]
    raise ValueError(
        f"Mismatched {kind} count ({len(sidecars)}) vs clip count ({len(clips)}): "
        "provide either 1 file/directory or 1 sidecar per --clip-ref."
    )


def build_experiment_plan(
    *,
    repo_root: Path | None = None,
    experiments: Sequence[str] = ("E1", "E2", "E3", "E4"),
    clip_ref: str | None = None,
    clip_refs: Sequence[str] | None = None,
    tracking_gt: str | None = None,
    tracking_gts: Sequence[str] | None = None,
    count_events_csv: str | None = None,
    count_events_csvs: Sequence[str] | None = None,
    detector_name: str = "yolov8s",
    weight_variant: str = "auto",
    dataset_yaml: str | None = None,
    thesis_evaluation: bool = True,
    max_frames: int | None = None,
    synthetic_low_light_gamma: float | None = None,
    disable_clahe: bool = False,
    export_dir: str = "data/reports/icca2027",
    strict: bool = False,
) -> list[dict[str, Any]]:
    """Build deterministic E1-E4 experiment execution steps from `experiments/*/config.yaml` (`[REQ-018.1-04]`)."""
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    requested = [str(code).strip().upper() for code in experiments if str(code).strip()]
    eff_variant = str(weight_variant or "auto").strip().lower()
    if eff_variant not in {"auto", "pretrained", "finetuned", "both"}:
        raise ValueError(
            f"Unsupported weight_variant {weight_variant!r}; expected auto, pretrained, finetuned, or both."
        )

    eff_gamma = validate_synthetic_low_light_gamma(synthetic_low_light_gamma)
    clips = _normalize_list_arg(clip_ref, clip_refs, deduplicate=True)
    mot_list = _normalize_list_arg(tracking_gt, tracking_gts, deduplicate=False)
    csv_list = _normalize_list_arg(count_events_csv, count_events_csvs, deduplicate=False)

    if strict:
        for c_rel in clips:
            norm_rel = str(c_rel).strip().replace("\\", "/")
            if norm_rel.startswith("/") or ":" in norm_rel:
                raise ValueError(
                    f"--clip-ref must be a repo-relative path under {root}, got {c_rel!r}."
                )
            c_abs = (root / norm_rel).resolve()
            if root not in c_abs.parents and c_abs != root:
                raise ValueError(
                    f"--clip-ref must stay inside repo_root ({root}), got {c_rel!r}."
                )
            if not c_abs.is_file():
                raise ValueError(
                    f"Missing --clip-ref video file: {c_rel!r}. Provide an existing clip under data/raw/."
                )

    plan: list[dict[str, Any]] = []

    for code in requested:
        rel_cfg = _EXPERIMENT_CONFIG_FILES.get(code)
        if not rel_cfg:
            raise ValueError(f"Unsupported experiment code: {code!r}")
        cfg = _load_yaml_dict(root / rel_cfg)
        base_flags = ["--experiment", code, "--auto-eval", "--repo-root", str(root)]
        if thesis_evaluation:
            base_flags.append("--thesis-evaluation")
        if max_frames is not None:
            base_flags.extend(["--max-frames", str(int(max_frames))])
        if eff_gamma is not None:
            base_flags.extend(["--synthetic-low-light-gamma", str(eff_gamma)])
        if disable_clahe:
            base_flags.append("--disable-clahe")

        if code == "E1":
            models = cfg.get("models") or [{"name": detector_name, "role": "primary_model"}]
            eff_ds_yaml = str(
                dataset_yaml or cfg.get("dataset_yaml") or "data/datasets/campus6/data.yaml"
            )
            if strict and not _resolve_existing_path(root, eff_ds_yaml).is_file():
                raise ValueError(
                    f"E1 requires an existing --dataset-yaml file, but {eff_ds_yaml!r} was not found."
                )
            variants_for_e1 = (
                ["pretrained", "finetuned"] if eff_variant == "both" else [eff_variant]
            )
            for m in models:
                m_name = str(m.get("name") or detector_name)
                for var_mode in variants_for_e1:
                    argv = [
                        *base_flags,
                        "--detector-name",
                        m_name,
                        "--weight-variant",
                        var_mode,
                        "--dataset-yaml",
                        eff_ds_yaml,
                    ]
                    if var_mode in {"auto", "pretrained"}:
                        argv.append("--register-pretrained")
                    plan.append(
                        {
                            "experiment_code": "E1",
                            "label": f"E1_detection_{m_name}_{var_mode}",
                            "config_file": rel_cfg,
                            "detector_name": m_name,
                            "weight_variant": var_mode,
                            "role": str(m.get("role") or "model"),
                            "argv": argv,
                        }
                    )
        elif code == "E2":
            if strict and not clips:
                raise ValueError(
                    "E2 tracking benchmark requires at least one --clip-ref video file "
                    "and matching --tracking-gt MOT 1.1 gt.txt file."
                )
            paired_mots = _pair_sidecars_with_clips(
                clips=clips, sidecars=mot_list, root=root, kind="mot", strict=strict
            )
            target_clips: list[str | None] = list(clips) if clips else [None]
            e2_variant = "finetuned" if eff_variant == "both" else eff_variant
            for idx, c_rel in enumerate(target_clips):
                mot_p = paired_mots[idx]
                if strict:
                    if not mot_p:
                        raise ValueError(
                            f"E2 tracking benchmark for clip {c_rel!r} requires --tracking-gt "
                            "(CVAT MOT 1.1 gt/gt.txt); refusing silent empty run."
                        )
                    mot_abs = _resolve_existing_path(root, mot_p)
                    if not mot_abs.exists():
                        raise ValueError(
                            f"E2 MOT 1.1 --tracking-gt path does not exist: {mot_p!r}."
                        )
                argv = [
                    *base_flags,
                    "--skip-t2",
                    "--detector-name",
                    detector_name,
                    "--weight-variant",
                    e2_variant,
                ]
                if e2_variant in {"auto", "pretrained"}:
                    argv.append("--register-pretrained")
                if c_rel:
                    argv.extend(["--clip-ref", c_rel])
                if mot_p:
                    argv.extend(["--tracking-gt", mot_p])
                clip_tag = f"_{Path(c_rel).stem}" if c_rel else ""
                plan.append(
                    {
                        "experiment_code": "E2",
                        "label": f"E2_tracking_{detector_name}{clip_tag}",
                        "config_file": rel_cfg,
                        "detector_name": detector_name,
                        "clip_ref": c_rel,
                        "tracking_gt": mot_p,
                        "tracker": str(cfg.get("tracker") or "bytetrack"),
                        "argv": argv,
                    }
                )
        elif code == "E3":
            if strict and not clips:
                raise ValueError(
                    "E3 counting benchmark requires at least one --clip-ref video file "
                    "and matching --count-events-csv sidecar file."
                )
            paired_csvs = _pair_sidecars_with_clips(
                clips=clips, sidecars=csv_list, root=root, kind="count CSV", strict=strict
            )
            target_clips = list(clips) if clips else [None]
            ablation = cfg.get("ablation") if isinstance(cfg.get("ablation"), dict) else {}
            anchor_modes = list(ablation.get("anchor_modes") or ["centroid", "bottom_center"])
            hyst_px = float(ablation.get("hysteresis_px", 12.0))
            confirm_f = int(ablation.get("confirm_frames", 2))
            e3_variant = "finetuned" if eff_variant == "both" else eff_variant
            for idx, c_rel in enumerate(target_clips):
                csv_p = paired_csvs[idx]
                if strict:
                    if not csv_p:
                        raise ValueError(
                            f"E3 counting benchmark for clip {c_rel!r} requires --count-events-csv "
                            "(manual counts/*.csv ground truth); refusing silent empty run."
                        )
                    if not _resolve_existing_path(root, csv_p).is_file():
                        raise ValueError(
                            f"E3 --count-events-csv file does not exist: {csv_p!r}."
                        )
                clip_tag = f"_{Path(c_rel).stem}" if c_rel else ""
                for mode in anchor_modes:
                    eff_hyst = 0.0 if mode == "centroid" else hyst_px
                    eff_confirm = 1 if mode == "centroid" else confirm_f
                    argv = [
                        *base_flags,
                        "--skip-t2",
                        "--detector-name",
                        detector_name,
                        "--weight-variant",
                        e3_variant,
                        "--anchor-mode",
                        str(mode),
                        "--hysteresis-px",
                        str(eff_hyst),
                        "--confirm-frames",
                        str(eff_confirm),
                    ]
                    if e3_variant in {"auto", "pretrained"}:
                        argv.append("--register-pretrained")
                    if c_rel:
                        argv.extend(["--clip-ref", c_rel])
                    if csv_p:
                        argv.extend(["--count-events-csv", csv_p])
                    plan.append(
                        {
                            "experiment_code": "E3",
                            "label": f"E3_counting_{mode}{clip_tag}",
                            "config_file": rel_cfg,
                            "detector_name": detector_name,
                            "clip_ref": c_rel,
                            "count_events_csv": csv_p,
                            "anchor_mode": str(mode),
                            "hysteresis_px": eff_hyst,
                            "confirm_frames": eff_confirm,
                            "argv": argv,
                        }
                    )
        elif code == "E4":
            if strict and not clips:
                raise ValueError(
                    "E4 real-time benchmark requires at least one --clip-ref video file."
                )
            target_clips = list(clips) if clips else [None]
            e4_variant = "finetuned" if eff_variant == "both" else eff_variant
            for c_rel in target_clips:
                argv = [
                    *base_flags,
                    "--skip-t2",
                    "--detector-name",
                    detector_name,
                    "--weight-variant",
                    e4_variant,
                ]
                if e4_variant in {"auto", "pretrained"}:
                    argv.append("--register-pretrained")
                if c_rel:
                    argv.extend(["--clip-ref", c_rel])
                clip_tag = f"_{Path(c_rel).stem}" if c_rel else ""
                plan.append(
                    {
                        "experiment_code": "E4",
                        "label": f"E4_realtime_direct_{detector_name}{clip_tag}",
                        "config_file": rel_cfg,
                        "detector_name": detector_name,
                        "clip_ref": c_rel,
                        "mode": "direct_rtsp_camera_to_server",
                        "argv": argv,
                    }
                )

    if plan:
        exp_dir_path = (root / export_dir).resolve()
        plan[-1]["argv"].extend(
            [
                "--export-csv",
                str(exp_dir_path / "e1_e4_summary.csv"),
                "--export-latex",
                str(exp_dir_path / "e1_e4_summary.tex"),
            ]
        )
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or preview reproducible IEEE-ICCA 2027 E1-E4 experiment benchmarks."
    )
    parser.add_argument(
        "--experiments",
        default="E1,E2,E3,E4",
        help="Comma-separated experiment codes to include (default: E1,E2,E3,E4).",
    )
    parser.add_argument(
        "--clip-ref",
        action="append",
        default=[],
        help="Repo-relative evaluation clip path (repeatable or comma-separated for multi-clip runs).",
    )
    parser.add_argument(
        "--tracking-gt",
        action="append",
        default=[],
        help="Path to MOT 1.1 gt.txt (repeatable, comma-separated, or directory for multi-clip E2).",
    )
    parser.add_argument(
        "--count-events-csv",
        action="append",
        default=[],
        help="Path to counts/*.csv sidecar (repeatable, comma-separated, or directory for multi-clip E3).",
    )
    parser.add_argument("--dataset-yaml", default=None, help="Override dataset YAML for E1.")
    parser.add_argument("--detector-name", default="yolov8s")
    parser.add_argument(
        "--weight-variant",
        choices=["auto", "pretrained", "finetuned", "both"],
        default="auto",
        help="Select COCO-pretrained, fine-tuned, auto, or both (E1 COCO vs fine-tuned comparison).",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--synthetic-low-light-gamma",
        type=float,
        default=None,
        help="Optional gamma > 1.0 (e.g. 2.5) synthetic low-light stress-test hook for LAB-CLAHE.",
    )
    parser.add_argument(
        "--disable-clahe",
        action="store_true",
        help="Disable LAB-CLAHE during execution for low-light ablation comparison.",
    )
    parser.add_argument("--export-dir", default="data/reports/icca2027")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--no-thesis-gate", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Execute planned runs (default is dry-run).")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without executing (default).")
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    codes = [c.strip().upper() for c in str(args.experiments).split(",") if c.strip()]
    eff_execute = bool(args.execute and not args.dry_run)
    plan = build_experiment_plan(
        repo_root=Path(args.repo_root).resolve() if args.repo_root else None,
        experiments=codes,
        clip_refs=args.clip_ref,
        tracking_gts=args.tracking_gt,
        count_events_csvs=args.count_events_csv,
        detector_name=args.detector_name,
        weight_variant=args.weight_variant,
        dataset_yaml=args.dataset_yaml,
        thesis_evaluation=not args.no_thesis_gate,
        max_frames=args.max_frames,
        synthetic_low_light_gamma=args.synthetic_low_light_gamma,
        disable_clahe=bool(args.disable_clahe),
        export_dir=args.export_dir,
        strict=eff_execute,
    )
    if not eff_execute:
        print(json.dumps({"dry_run": True, "steps": plan}, indent=2))
        return 0

    from video_analytics.evaluation.runner import main as eval_main

    for step in plan:
        step_argv = list(step["argv"])
        if args.database_url:
            step_argv.extend(["--database-url", args.database_url])
        rc = eval_main(step_argv)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
