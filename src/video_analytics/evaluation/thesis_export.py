"""DB-backed E1-E4 Thesis Experiment Summarizer & CSV / Booktabs LaTeX Exporter (`[REQ-MLC-05]`)."""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

_IPV4_RE = re.compile(r"(?<![0-9])(?:\d{1,3}\.){3}\d{1,3}(?:[:_]\d+)?(?![0-9])")
_CRED_RE = re.compile(r"://[^/@\s]+@")


def sanitize_clip_ref_for_export(clip_ref: str | None) -> str:
    """Redact embedded LAN IPv4 addresses or stream credentials before thesis CSV/LaTeX export."""
    if not clip_ref:
        return ""
    cleaned = _CRED_RE.sub("://", str(clip_ref).strip())
    cleaned = _IPV4_RE.sub("cam_host", cleaned)
    return cleaned

from sqlalchemy import select
from sqlalchemy.orm import Session

from video_analytics.storage.models import (
    CountValidation,
    Dataset,
    EvaluationRun,
    HardwareConfig,
    ModelVersion,
)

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
    "avg_fps",
    "latency_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "gpu",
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
    stmt = select(EvaluationRun)
    if experiment_code is not None:
        stmt = stmt.where(EvaluationRun.experiment_code == experiment_code)
    if dataset_id is not None:
        stmt = stmt.where(EvaluationRun.dataset_id == dataset_id)
    stmt = stmt.order_by(
        EvaluationRun.experiment_code.asc(),
        EvaluationRun.run_at.desc(),
        EvaluationRun.run_id.desc(),
    ).limit(limit)

    runs = list(session.scalars(stmt).all())
    if not runs:
        return []

    model_ids = {
        mid
        for r in runs
        for mid in (r.detector_model_id, r.tracker_model_id)
        if mid is not None
    }
    ds_ids = {r.dataset_id for r in runs if r.dataset_id is not None}
    cfg_ids = {r.config_id for r in runs if r.config_id is not None}
    run_ids = [int(r.run_id) for r in runs]

    models = (
        {
            int(m.model_id): m
            for m in session.scalars(
                select(ModelVersion).where(ModelVersion.model_id.in_(model_ids))
            ).all()
        }
        if model_ids
        else {}
    )
    datasets = (
        {
            int(d.dataset_id): d
            for d in session.scalars(
                select(Dataset).where(Dataset.dataset_id.in_(ds_ids))
            ).all()
        }
        if ds_ids
        else {}
    )
    configs = (
        {
            int(c.config_id): c
            for c in session.scalars(
                select(HardwareConfig).where(HardwareConfig.config_id.in_(cfg_ids))
            ).all()
        }
        if cfg_ids
        else {}
    )
    counts_by_run: dict[int, list[CountValidation]] = defaultdict(list)
    for cv_row in session.scalars(
        select(CountValidation).where(CountValidation.run_id.in_(run_ids))
    ).all():
        counts_by_run[int(cv_row.run_id)].append(cv_row)

    out: list[dict[str, Any]] = []
    for r in runs:
        det = models.get(int(r.detector_model_id))
        trk = models.get(int(r.tracker_model_id)) if r.tracker_model_id is not None else None
        ds = datasets.get(int(r.dataset_id)) if r.dataset_id is not None else None
        hw = configs.get(int(r.config_id)) if r.config_id is not None else None
        sb = r.size_bucket_metrics_json or {}
        eval_params = r.eval_params_json or {}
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
                "counting_accuracy_pct": _compute_mean_counting_accuracy(
                    counts_by_run.get(int(r.run_id), ())
                ),
                "avg_fps": r.avg_fps,
                "latency_ms": r.latency_ms,
                "latency_p50_ms": r.latency_p50_ms,
                "latency_p95_ms": r.latency_p95_ms,
                "latency_p99_ms": r.latency_p99_ms,
                "gpu": hw.gpu if hw is not None else None,
                "config_hash": r.config_hash or "",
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


def export_experiments_latex(
    rows: Sequence[Mapping[str, Any]],
    *,
    caption: str = "E1--E4 Quantitative Evaluation Summary (NVIDIA GTX 1080 FP32)",
    label: str = "tab:experiments_summary",
) -> str:
    """Render DB-backed E1-E4 rows into a publication-ready `booktabs` LaTeX table."""
    lines: list[str] = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llllrrrrrrrrl}",
        r"\toprule",
        (
            r"Exp & Detector & Split & Runtime & mAP@0.5 & $\mathrm{AP}_S$ & $\mathrm{AP}_L$ "
            r"& MOTA (\%) & IDF1 (\%) & Count Acc (\%) & FPS & p50/p95/p99 (ms) & Hash \\"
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
            _latex_escape(r.get("experiment_code", "-")),
            _latex_escape(f"{r.get('model_name', '-')} ({r.get('model_version', '-')})"),
            _latex_escape(r.get("split_name", "-")),
            _latex_escape(r.get("runtime_backend", "pytorch")),
            _fmt_num(r.get("map_50"), 3),
            _fmt_num(r.get("ap_small"), 3),
            _fmt_num(r.get("ap_large"), 3),
            _fmt_num(r.get("mota"), 2),
            _fmt_num(r.get("idf1"), 2),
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
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"

