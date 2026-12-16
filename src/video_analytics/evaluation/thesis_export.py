"""DB-backed E1-E4 Thesis Experiment Summarizer & CSV / Booktabs LaTeX Exporter (`[REQ-MLC-05]`)."""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from sqlalchemy.orm import Session

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES
from video_analytics.storage.models import CountValidation
from video_analytics.storage.repositories import AnalyticsRepository

_IPV4_RE = re.compile(r"(?<![0-9])(?:\d{1,3}\.){3}\d{1,3}(?:[:_]\d+)?(?![0-9])")
_CRED_RE = re.compile(r"://[^/@\s]+@")


def sanitize_clip_ref_for_export(clip_ref: str | None) -> str:
    """Redact embedded LAN IPv4 addresses or stream credentials before thesis CSV/LaTeX export."""
    if not clip_ref:
        return ""
    cleaned = _CRED_RE.sub("://", str(clip_ref).strip())
    cleaned = _IPV4_RE.sub("cam_host", cleaned)
    return cleaned


CSV_FIELDNAMES: tuple[str, ...] = (
    "run_id",
    "experiment_code",
    "model_name",
    "model_version",
    "tracker_name",
    "dataset_label",
    "split_name",
    "precision",
    "recall",
    "f1_score",
    "map_50",
    "map_50_95",
    "ap_small",
    "ap_medium",
    "ap_large",
    "mota",
    "idf1",
    "id_switch_rate",
    "counting_accuracy_pct",
    "aggregate_counting_accuracy_pct",
    "zero_gt_false_positive_total",
    "avg_fps",
    "latency_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "gpu",
    "synthetic_low_light_gamma",
    "clahe_activated_frames",
    "config_hash",
    "run_at",
)


def _compute_mean_counting_accuracy(rows: Sequence[CountValidation]) -> float | None:
    scores: list[float] = []
    for cv in rows:
        gt = int(cv.manual_ground_truth_count)
        sys_cnt = int(cv.system_output_count)
        if gt <= 0:
            continue
        acc = max(0.0, (1.0 - abs(gt - sys_cnt) / float(gt)) * 100.0)
        scores.append(acc)
    if not scores:
        return None
    return float(sum(scores) / len(scores))


def summarize_experiment_runs(
    session: Session,
    *,
    experiment_code: str | None = None,
    dataset_id: int | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query Domain 3 EvaluationRuns with batch-hydrated ModelVersion, Dataset, HardwareConfig, and Counts."""
    runs, models, datasets, configs, counts_by_run = AnalyticsRepository(
        session
    ).load_experiment_summary_bundle(
        experiment_code=experiment_code,
        dataset_id=dataset_id,
        limit=limit,
    )
    if not runs:
        return []

    out: list[dict[str, Any]] = []
    for r in runs:
        det = models.get(int(r.detector_model_id))
        trk = models.get(int(r.tracker_model_id)) if r.tracker_model_id is not None else None
        ds = datasets.get(int(r.dataset_id)) if r.dataset_id is not None else None
        hw = configs.get(int(r.config_id)) if r.config_id is not None else None
        sb = r.size_bucket_metrics_json or {}
        eval_params = r.eval_params_json or {}
        cnt_summary = eval_params.get("counting_summary") if isinstance(eval_params, dict) else None
        telemetry = eval_params.get("telemetry") if isinstance(eval_params, dict) else None
        run_counts = counts_by_run.get(int(r.run_id), ())
        agg_cnt_acc: float | None = (
            cnt_summary.get("aggregate_accuracy_pct")
            if isinstance(cnt_summary, dict)
            else None
        )
        zero_gt_fp_tot: int = (
            int(cnt_summary.get("zero_gt_false_positive_total", 0))
            if isinstance(cnt_summary, dict)
            else sum(
                int(cv.system_output_count)
                for cv in run_counts
                if int(cv.manual_ground_truth_count) == 0 and int(cv.system_output_count) > 0
            )
        )
        if agg_cnt_acc is None and run_counts:
            tot_gt = sum(max(0, int(cv.manual_ground_truth_count)) for cv in run_counts)
            tot_sys = sum(max(0, int(cv.system_output_count)) for cv in run_counts)
            if tot_gt > 0:
                tot_err = sum(
                    abs(int(cv.manual_ground_truth_count) - int(cv.system_output_count))
                    for cv in run_counts
                )
                agg_cnt_acc = round(max(0.0, (1.0 - float(tot_err) / float(tot_gt)) * 100.0), 2)
            elif tot_sys > 0:
                agg_cnt_acc = 0.0
        dataset_label = (
            f"{ds.name} ({ds.version})"
            if ds is not None
            else (sanitize_clip_ref_for_export(r.clip_ref) or "-")
        )
        out.append(
            {
                "run_id": int(r.run_id),
                "experiment_code": r.experiment_code,
                "model_name": det.name if det is not None else str(r.detector_model_id),
                "model_version": det.version if det is not None else "-",
                "tracker_name": trk.name if trk is not None else "-",
                "dataset_label": dataset_label,
                "split_name": r.split_name or ("clip" if r.clip_ref or r.clip_id else "-"),
                "runtime_backend": eval_params.get("runtime_backend", "pytorch"),
                "precision": r.precision,
                "recall": r.recall,
                "f1_score": r.f1_score,
                "map_50": r.map_50,
                "map_50_95": r.map_50_95,
                "ap_small": sb.get("ap_small"),
                "ap_medium": sb.get("ap_medium"),
                "ap_large": sb.get("ap_large"),
                "mota": r.mota,
                "idf1": r.idf1,
                "id_switch_rate": r.id_switch_rate,
                "counting_accuracy_pct": _compute_mean_counting_accuracy(run_counts),
                "aggregate_counting_accuracy_pct": agg_cnt_acc,
                "zero_gt_false_positive_total": zero_gt_fp_tot,
                "avg_fps": r.avg_fps,
                "latency_ms": r.latency_ms,
                "latency_p50_ms": r.latency_p50_ms,
                "latency_p95_ms": r.latency_p95_ms,
                "latency_p99_ms": r.latency_p99_ms,
                "gpu": hw.gpu if hw is not None else None,
                "config_hash": r.config_hash or "",
                "synthetic_low_light_gamma": (
                    eval_params.get("synthetic_low_light_gamma")
                    if isinstance(eval_params, dict)
                    else None
                ),
                "clahe_activated_frames": (
                    telemetry.get("clahe_activated_frames")
                    if isinstance(telemetry, dict)
                    else None
                ),
                "run_at": r.run_at.isoformat() if r.run_at is not None else "",
            }
        )
    return out


def export_experiments_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Serialize E1-E4 experiment summary rows cleanly into RFC 4180 CSV."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_FIELDNAMES), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in CSV_FIELDNAMES})
    return buf.getvalue()


def _latex_escape(val: Any) -> str:
    text = str(val)
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    for src, dst in replacements:
        text = text.replace(src, dst)
    return text


def _fmt_num(val: Any, decimals: int = 3) -> str:
    if val is None or val == "":
        return "--"
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return _latex_escape(val)


def _infer_hardware_caption(rows: Sequence[Mapping[str, Any]]) -> str:
    """Derive a truthful hardware caption from recorded rows instead of hardcoding a GPU (`[REQ-018-06]`)."""
    gpus = []
    for r in rows:
        g = str(r.get("gpu") or "").strip()
        if g and g not in gpus:
            gpus.append(g)
    if len(gpus) == 1:
        return f"E1--E4 Quantitative Evaluation Summary ({gpus[0]})"
    if len(gpus) > 1:
        return f"E1--E4 Quantitative Evaluation Summary ({'; '.join(gpus[:2])})"
    return "E1--E4 Quantitative Evaluation Summary"


def export_experiments_latex(
    rows: Sequence[Mapping[str, Any]],
    *,
    caption: str | None = None,
    label: str = "tab:experiments_summary",
    double_column: bool = True,
) -> str:
    """Render DB-backed E1-E4 rows into a publication-ready IEEE `booktabs` LaTeX table (`[REQ-018-06]`, `[REQ-018.1-03]`)."""
    eff_caption = caption if caption is not None else _infer_hardware_caption(rows)
    table_env = "table*" if double_column else "table"
    box_width = r"\textwidth" if double_column else r"\columnwidth"
    lines: list[str] = [
        f"\\begin{{{table_env}}}[t]",
        r"\centering",
        f"\\caption{{{_latex_escape(eff_caption)}}}",
        f"\\label{{{label}}}",
        f"\\resizebox{{{box_width}}}{{!}}{{%",
        r"\begin{tabular}{llllrrrrrrrrrrrrrrl}",
        r"\toprule",
        (
            r"Exp & Detector & Split & Runtime & P & R & F1 & mAP@0.5 & mAP@0.5:0.95 "
            r"& $\mathrm{AP}_S$ & $\mathrm{AP}_M$ & $\mathrm{AP}_L$ "
            r"& MOTA (\%) & IDF1 (\%) & IDSW (\%) & Count Acc (\%) & FPS & p50/p95/p99 (ms) & Hash \\"
        ),
        r"\midrule",
    ]
    for r in rows:
        lat_bundle = (
            f"{_fmt_num(r.get('latency_p50_ms'), 1)}/"
            f"{_fmt_num(r.get('latency_p95_ms'), 1)}/"
            f"{_fmt_num(r.get('latency_p99_ms'), 1)}"
        )
        short_hash = str(r.get("config_hash") or "")[:8] or "--"
        cells = [
            _latex_escape(r.get("experiment_code") or "-"),
            _latex_escape(f"{r.get('model_name') or '-'} ({r.get('model_version') or '-'})"),
            _latex_escape(r.get("split_name") or "-"),
            _latex_escape(r.get("runtime_backend") or "pytorch"),
            _fmt_num(r.get("precision"), 3),
            _fmt_num(r.get("recall"), 3),
            _fmt_num(r.get("f1_score"), 3),
            _fmt_num(r.get("map_50"), 3),
            _fmt_num(r.get("map_50_95"), 3),
            _fmt_num(r.get("ap_small"), 3),
            _fmt_num(r.get("ap_medium"), 3),
            _fmt_num(r.get("ap_large"), 3),
            _fmt_num(r.get("mota"), 2),
            _fmt_num(r.get("idf1"), 2),
            _fmt_num(r.get("id_switch_rate"), 2),
            _fmt_num(r.get("counting_accuracy_pct"), 2),
            _fmt_num(r.get("avg_fps"), 1),
            lat_bundle,
            _latex_escape(short_hash),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            f"\\end{{{table_env}}}",
        ]
    )
    return "\n".join(lines) + "\n"


def _resolve_per_class_label(row: Mapping[str, Any]) -> str:
    """Resolve display label without falsy-zero erasure (`class_id=0` -> `'person'`, `[REQ-018.1-03]`)."""
    raw_name = row.get("class_name")
    if raw_name is not None and str(raw_name).strip():
        return str(raw_name).strip()
    raw_cid = row.get("class_id")
    if raw_cid is not None and raw_cid != "":
        try:
            cid_int = int(raw_cid)
            return EXPECTED_CAMPUS_CLASSES.get(cid_int, str(cid_int))
        except (TypeError, ValueError):
            return str(raw_cid)
    return "-"


def export_per_class_latex(
    rows: Sequence[Mapping[str, Any]],
    *,
    caption: str = "Per-Class Detection Performance on UCSY Gate A Test Split",
    label: str = "tab:per_class_detection",
    double_column: bool = False,
) -> str:
    """Render per-class detection metrics (`evaluation_metrics_by_class`) into IEEE `booktabs` LaTeX (`[REQ-018-06]`, `[REQ-018.1-03]`)."""
    table_env = "table*" if double_column else "table"
    lines: list[str] = [
        f"\\begin{{{table_env}}}[t]",
        r"\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Class & Precision & Recall & F1 & mAP@0.5 & mAP@0.5:0.95 \\",
        r"\midrule",
    ]
    for r in rows:
        cname = _resolve_per_class_label(r)
        cells = [
            _latex_escape(cname),
            _fmt_num(r.get("precision"), 3),
            _fmt_num(r.get("recall"), 3),
            _fmt_num(r.get("f1_score"), 3),
            _fmt_num(r.get("map_50"), 3),
            _fmt_num(r.get("map_50_95"), 3),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            f"\\end{{{table_env}}}",
        ]
    )
    return "\n".join(lines) + "\n"


def export_confusion_matrix_latex(
    labels: Sequence[str],
    matrix: Sequence[Sequence[int]],
    *,
    caption: str = "Detection Confusion Matrix (Rows: Ground Truth, Columns: Predicted)",
    label: str = "tab:confusion_matrix",
    double_column: bool = False,
) -> str:
    """Render a `C+1 x C+1` confusion matrix into IEEE `booktabs` LaTeX (`[REQ-018-06]`, `[REQ-018.1-03]`)."""
    table_env = "table*" if double_column else "table"
    box_width = r"\textwidth" if double_column else r"\columnwidth"
    eff_labels = list(labels)
    if not eff_labels:
        return (
            f"\\begin{{{table_env}}}[t]\n"
            "\\centering\n"
            f"\\caption{{{_latex_escape(caption)}}}\n"
            f"\\label{{{label}}}\n"
            "\\begin{tabular}{l}\n"
            "\\toprule\n"
            "No confusion matrix data available \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            f"\\end{{{table_env}}}\n"
        )
    n_cols = len(eff_labels)
    col_spec = "l" + ("r" * n_cols)
    header = "GT \\textbackslash\\ Pred & " + " & ".join(_latex_escape(lb) for lb in eff_labels) + r" \\"
    lines: list[str] = [
        f"\\begin{{{table_env}}}[t]",
        r"\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\resizebox{{{box_width}}}{{!}}{{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for idx, row_label in enumerate(eff_labels):
        raw_vals = list(matrix[idx]) if idx < len(matrix) else []
        padded = [int(raw_vals[j]) if j < len(raw_vals) else 0 for j in range(n_cols)]
        cells = [_latex_escape(row_label)] + [str(v) for v in padded]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            f"\\end{{{table_env}}}",
        ]
    )
    return "\n".join(lines) + "\n"


def write_latex_export_bundle(
    session: Session,
    tex_path: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    *,
    preferred_run_id: int | None = None,
) -> dict[str, Path]:
    """Write main `table*` summary `.tex` plus sibling `*_per_class.tex` and `*_confusion_matrix.tex` (`[REQ-018.1-03]`)."""
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(export_experiments_latex(summary_rows), encoding="utf-8")
    written: dict[str, Path] = {"summary": tex_path}

    repo = AnalyticsRepository(session)
    candidate_ids = [
        int(row["run_id"])
        for row in summary_rows
        if row.get("run_id") is not None
    ]
    class_rows, cm_payload = repo.load_latest_detection_latex_artifacts(
        preferred_run_id=preferred_run_id,
        candidate_run_ids=candidate_ids or None,
    )
    if class_rows:
        per_class_dicts = [
            {
                "class_id": int(row.class_id),
                "precision": row.precision,
                "recall": row.recall,
                "f1_score": row.f1_score,
                "map_50": row.map_50,
                "map_50_95": row.map_50_95,
            }
            for row in class_rows
        ]
        pc_path = tex_path.with_name(f"{tex_path.stem}_per_class{tex_path.suffix}")
        pc_path.write_text(export_per_class_latex(per_class_dicts), encoding="utf-8")
        written["per_class"] = pc_path

    if cm_payload is not None:
        cm_path = tex_path.with_name(
            f"{tex_path.stem}_confusion_matrix{tex_path.suffix}"
        )
        cm_path.write_text(
            export_confusion_matrix_latex(cm_payload["labels"], cm_payload["matrix"]),
            encoding="utf-8",
        )
        written["confusion_matrix"] = cm_path

    return written

