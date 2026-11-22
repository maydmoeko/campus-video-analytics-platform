"""Evaluation metrics and 4-Gate testing package for thesis experiments E1-E4 (Slides 30-31)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_analytics.evaluation.gate_runner import GateEvaluationRunner


@dataclass(frozen=True)
class DetectionMetrics:
    """YOLOv8 detection metrics (Slide 30)."""

    precision: float
    recall: float
    f1_score: float
    map_50: float
    map_50_95: float
    inference_time_ms: float


def compute_counting_accuracy(gt_count: int, system_count: int) -> float:
    """Compute Counting Accuracy percentage per Slide 31:

    Counting Accuracy = (1 - |GT - Count| / GT) * 100
    Target: > 90%
    """
    if gt_count <= 0:
        raise ValueError("gt_count must be > 0 to compute Counting Accuracy")
    accuracy = (1.0 - abs(gt_count - system_count) / float(gt_count)) * 100.0
    return max(0.0, accuracy)


def compute_id_switch_rate(id_switches: int, gt_tracks: int) -> float:
    """Compute ID Switch Rate percentage per Slide 31:

    ID Switch Rate = (IDSW / number of GT tracks) * 100
    Target: < 5%
    """
    if gt_tracks <= 0:
        raise ValueError("gt_tracks must be > 0 to compute ID Switch Rate")
    return (float(id_switches) / float(gt_tracks)) * 100.0


def compute_mota(fp: int, fn: int, idsw: int, gt: int) -> float:
    """Compute Multi-Object Tracking Accuracy (MOTA) percentage per Slide 31:

    MOTA = (1 - (FP + FN + IDSW) / GT) * 100
    Target: > 75%
    """
    if gt <= 0:
        raise ValueError("gt must be > 0 to compute MOTA")
    return (1.0 - float(fp + fn + idsw) / float(gt)) * 100.0


def compute_idf1(idtp: int, idfp: int, idfn: int) -> float:
    """Compute ID F1 score (IDF1) percentage per Slide 31:

    IDF1 = (2 * IDTP) / (2 * IDTP + IDFP + IDFN) * 100
    Target: > 70%
    """
    denom = 2 * idtp + idfp + idfn
    if denom <= 0:
        raise ValueError("Denominator (2*IDTP + IDFP + IDFN) must be > 0 to compute IDF1")
    return (2.0 * float(idtp) / float(denom)) * 100.0


def __getattr__(name: str):
    if name == "GateEvaluationRunner":
        from video_analytics.evaluation.gate_runner import GateEvaluationRunner

        return GateEvaluationRunner
    if name in {
        "export_experiments_csv",
        "export_experiments_latex",
        "summarize_experiment_runs",
    }:
        from video_analytics.evaluation import thesis_export

        return getattr(thesis_export, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DetectionMetrics",
    "GateEvaluationRunner",
    "compute_counting_accuracy",
    "compute_id_switch_rate",
    "compute_idf1",
    "compute_mota",
    "export_experiments_csv",
    "export_experiments_latex",
    "summarize_experiment_runs",
]
