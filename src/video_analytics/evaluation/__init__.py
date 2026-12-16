"""Evaluation metrics and 4-Gate testing package for thesis experiments E1-E4 (Slides 30-31)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES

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


def compute_aggregate_counting_metrics(
    expected_counts: Mapping[tuple[int, str], int],
    system_counts: Mapping[tuple[int, str], int],
) -> dict[str, Any]:
    """Compute macro-averaged & aggregate total-crossing counting accuracy plus `GT=0` false positives (`[REQ-018.1-05]`).

    * `macro_accuracy_pct`: unweighted mean of per-`(class, direction)` accuracies over keys with `GT > 0`.
    * `aggregate_accuracy_pct`: `max(0, (1 - sum_k |GT_k - SYS_k| / sum_k GT_k) * 100)` across the
      full union of expected and predicted `(class, direction)` keys so false-positive crossings on
      `GT = 0` classes explicitly penalize aggregate accuracy.
    * `zero_gt_false_positives`: mapping of `"{class_name}:{direction}" -> sys_count` for keys with `GT == 0` and `SYS > 0`.
    """
    norm_expected: dict[tuple[int, str], int] = {}
    for key, raw_val in expected_counts.items():
        norm_key = (int(key[0]), str(key[1]).strip().upper())
        norm_expected[norm_key] = norm_expected.get(norm_key, 0) + max(0, int(raw_val))

    norm_system: dict[tuple[int, str], int] = {}
    for key, raw_val in system_counts.items():
        norm_key = (int(key[0]), str(key[1]).strip().upper())
        norm_system[norm_key] = norm_system.get(norm_key, 0) + max(0, int(raw_val))

    macro_scores: list[float] = []
    all_keys = sorted(set(norm_expected.keys()) | set(norm_system.keys()))
    total_gt = 0
    total_sys = 0
    total_abs_err = 0
    zero_gt_fps: dict[str, int] = {}

    for cid, direction in all_keys:
        gt_val = norm_expected.get((cid, direction), 0)
        sys_val = norm_system.get((cid, direction), 0)
        total_gt += gt_val
        total_sys += sys_val
        total_abs_err += abs(gt_val - sys_val)
        if gt_val > 0:
            macro_scores.append(compute_counting_accuracy(gt_val, sys_val))
        elif sys_val > 0:
            label = f"{EXPECTED_CAMPUS_CLASSES.get(cid, cid)}:{direction}"
            zero_gt_fps[label] = sys_val

    macro_acc = round(sum(macro_scores) / len(macro_scores), 2) if macro_scores else None
    if total_gt > 0:
        agg_acc: float | None = round(
            max(0.0, (1.0 - float(total_abs_err) / float(total_gt)) * 100.0), 2
        )
    elif total_sys > 0:
        agg_acc = 0.0
    else:
        agg_acc = None
    return {
        "macro_accuracy_pct": macro_acc,
        "aggregate_accuracy_pct": agg_acc,
        "total_gt_crossings": total_gt,
        "total_system_crossings": total_sys,
        "total_abs_error": total_abs_err,
        "zero_gt_false_positives": dict(sorted(zero_gt_fps.items())),
        "zero_gt_false_positive_total": sum(zero_gt_fps.values()),
    }


def compute_id_switch_rate(id_switches: int, gt_tracks: int) -> float:
    """Compute ID Switch Rate percentage per Slide 31 (`[REQ-018.1-05]`):

    ID Switch Rate = (IDSW / N_gt_tracks) * 100
    where `gt_tracks` is the number of distinct ground-truth track identities (`len(gt_id_set)`).
    Target: < 5%
    """
    if gt_tracks <= 0:
        raise ValueError("gt_tracks must be > 0 to compute ID Switch Rate")
    return (float(id_switches) / float(gt_tracks)) * 100.0


def compute_mota(fp: int, fn: int, idsw: int, gt: int) -> float:
    """Compute CLEAR Multi-Object Tracking Accuracy (MOTA) percentage (`[REQ-018.1-05]`):

    MOTA = (1 - (FP + FN + IDSW) / GT_detections) * 100
    where `gt` (`GT_detections = sum_t g_t`) is the total number of frame-level ground-truth
    object observations across evaluated frames (distinct from unique track count `gt_tracks`
    used in `compute_id_switch_rate`). Target: > 75%.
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
        "export_confusion_matrix_latex",
        "export_experiments_csv",
        "export_experiments_latex",
        "export_per_class_latex",
        "summarize_experiment_runs",
        "write_latex_export_bundle",
    }:
        from video_analytics.evaluation import thesis_export

        return getattr(thesis_export, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DetectionMetrics",
    "GateEvaluationRunner",
    "compute_aggregate_counting_metrics",
    "compute_counting_accuracy",
    "compute_id_switch_rate",
    "compute_idf1",
    "compute_mota",
    "export_confusion_matrix_latex",
    "export_experiments_csv",
    "export_experiments_latex",
    "export_per_class_latex",
    "summarize_experiment_runs",
    "write_latex_export_bundle",
]
