"""YAML-Driven IEEE-ICCA 2027 Experiment Matrix Runner (E1-E4) (`[REQ-018-05]`).

Reads `experiments/E1_model_scale/config.yaml`, `E2_tracking/config.yaml`,
`E3_counting/config.yaml`, and `E4_realtime/config.yaml` so every paper experiment,
ablation (`centroid` vs `bottom_center` + hysteresis), and `.csv`/`.tex` export runs
reproducibly from canonical YAML specs.

Defaults to `--dry-run` (prints the exact execution plan and CLI commands).
Pass `--execute` to run the planned evaluations and write exports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from video_analytics.common.paths import get_repo_root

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


def build_experiment_plan(
    *,
    repo_root: Path | None = None,
    experiments: Sequence[str] = ("E1", "E2", "E3", "E4"),
    clip_ref: str | None = None,
    tracking_gt: str | None = None,
    count_events_csv: str | None = None,
    detector_name: str = "yolov8s",
    thesis_evaluation: bool = True,
    max_frames: int | None = None,
    export_dir: str = "data/reports/icca2027",
) -> list[dict[str, Any]]:
    """Build deterministic E1-E4 experiment execution steps from `experiments/*/config.yaml`."""
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    requested = [str(code).strip().upper() for code in experiments if str(code).strip()]
    plan: list[dict[str, Any]] = []

    for code in requested:
        rel_cfg = _EXPERIMENT_CONFIG_FILES.get(code)
        if not rel_cfg:
            raise ValueError(f"Unsupported experiment code: {code!r}")
        cfg = _load_yaml_dict(root / rel_cfg)
        base_flags = ["--experiment", code, "--auto-eval"]
        if thesis_evaluation:
            base_flags.append("--thesis-evaluation")
        if max_frames is not None:
            base_flags.extend(["--max-frames", str(int(max_frames))])

        if code == "E1":
            models = cfg.get("models") or [{"name": detector_name, "role": "primary_model"}]
            dataset_yaml = str(cfg.get("dataset_yaml") or "data/datasets/campus6/data.yaml")
            for m in models:
                m_name = str(m.get("name") or detector_name)
                argv = [
                    *base_flags,
                    "--detector-name",
                    m_name,
                    "--dataset-yaml",
                    dataset_yaml,
                ]
                plan.append(
                    {
                        "experiment_code": "E1",
                        "label": f"E1_detection_{m_name}",
                        "config_file": rel_cfg,
                        "detector_name": m_name,
                        "role": str(m.get("role") or "model"),
                        "argv": argv,
                    }
                )
        elif code == "E2":
            argv = [*base_flags, "--detector-name", detector_name]
            if clip_ref:
                argv.extend(["--clip-ref", clip_ref])
            if tracking_gt:
                argv.extend(["--tracking-gt", tracking_gt])
            plan.append(
                {
                    "experiment_code": "E2",
                    "label": f"E2_tracking_{detector_name}",
                    "config_file": rel_cfg,
                    "detector_name": detector_name,
                    "tracker": str(cfg.get("tracker") or "bytetrack"),
                    "argv": argv,
                }
            )
        elif code == "E3":
            ablation = cfg.get("ablation") if isinstance(cfg.get("ablation"), dict) else {}
            anchor_modes = list(ablation.get("anchor_modes") or ["centroid", "bottom_center"])
            hyst_px = float(ablation.get("hysteresis_px", 12.0))
            confirm_f = int(ablation.get("confirm_frames", 2))
            for mode in anchor_modes:
                eff_hyst = 0.0 if mode == "centroid" else hyst_px
                eff_confirm = 1 if mode == "centroid" else confirm_f
                argv = [
                    *base_flags,
                    "--detector-name",
                    detector_name,
                    "--anchor-mode",
                    str(mode),
                    "--hysteresis-px",
                    str(eff_hyst),
                    "--confirm-frames",
                    str(eff_confirm),
                ]
                if clip_ref:
                    argv.extend(["--clip-ref", clip_ref])
                if count_events_csv:
                    argv.extend(["--count-events-csv", count_events_csv])
                plan.append(
                    {
                        "experiment_code": "E3",
                        "label": f"E3_counting_{mode}",
                        "config_file": rel_cfg,
                        "detector_name": detector_name,
                        "anchor_mode": str(mode),
                        "hysteresis_px": eff_hyst,
                        "confirm_frames": eff_confirm,
                        "argv": argv,
                    }
                )
        elif code == "E4":
            argv = [*base_flags, "--detector-name", detector_name]
            if clip_ref:
                argv.extend(["--clip-ref", clip_ref])
            plan.append(
                {
                    "experiment_code": "E4",
                    "label": f"E4_realtime_direct_{detector_name}",
                    "config_file": rel_cfg,
                    "detector_name": detector_name,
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
    parser.add_argument("--clip-ref", default=None, help="Relative path to Gate A evaluation clip.")
    parser.add_argument("--tracking-gt", default=None, help="Path to MOT 1.1 gt.txt for E2.")
    parser.add_argument("--count-events-csv", default=None, help="Path to counts/*.csv sidecar for E3.")
    parser.add_argument("--detector-name", default="yolov8s")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--export-dir", default="data/reports/icca2027")
    parser.add_argument("--no-thesis-gate", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Execute planned runs (default is dry-run).")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without executing (default).")
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    codes = [c.strip().upper() for c in str(args.experiments).split(",") if c.strip()]
    plan = build_experiment_plan(
        experiments=codes,
        clip_ref=args.clip_ref,
        tracking_gt=args.tracking_gt,
        count_events_csv=args.count_events_csv,
        detector_name=args.detector_name,
        thesis_evaluation=not args.no_thesis_gate,
        max_frames=args.max_frames,
        export_dir=args.export_dir,
    )
    if not args.execute or args.dry_run:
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
