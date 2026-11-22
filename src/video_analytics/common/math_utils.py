"""Shared linear assignment and bounding-box geometry utilities."""

from __future__ import annotations

import math

import numpy as np

try:  # Optional C-accelerated solver when SciPy is installed
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except Exception:  # pragma: no cover - optional runtime dependency
    _scipy_lsa = None  # type: ignore[assignment]


_INFEASIBLE_COST = 1e9


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU for `(N, 4)` and `(M, 4)` `[x1, y1, x2, y2]` arrays."""
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0] if a.ndim == 2 else 0, b.shape[0] if b.ndim == 2 else 0), dtype=np.float64)

    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-12), 0.0)


def _sanitize_cost_matrix(cost_matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(cost_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D cost matrix, got shape {arr.shape}")
    if np.any(np.isnan(arr)):
        raise ValueError("Cost matrix must not contain NaN values")
    finite_mask = np.isfinite(arr)
    if not np.all(finite_mask):
        finite_vals = arr[finite_mask]
        span = float(np.max(np.abs(finite_vals))) if finite_vals.size > 0 else 1.0
        big_m = max(_INFEASIBLE_COST, span * 1000.0 + 1e6)
        arr = np.where(np.isposinf(arr), big_m, arr)
        arr = np.where(np.isneginf(arr), -big_m, arr)
    return arr


def _kuhn_munkres_python(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(min(r, c)^2 * max(r, c)) shortest-augmenting-path Hungarian solver."""
    n_rows, n_cols = cost_matrix.shape
    transposed = n_rows > n_cols
    mat = cost_matrix.T if transposed else cost_matrix
    n, m = mat.shape  # guaranteed n <= m

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    rows_list = mat.tolist()

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_vals = rows_list[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row_vals[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] != 0:
            r_idx, c_idx = p[j] - 1, j - 1
            if transposed:
                pairs.append((c_idx, r_idx))
            else:
                pairs.append((r_idx, c_idx))
    pairs.sort(key=lambda pair: pair[0])
    return (
        np.array([r for r, _ in pairs], dtype=np.int64),
        np.array([c for _, c in pairs], dtype=np.int64),
    )


def linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve rectangular minimum-weight linear assignment cleanly with or without SciPy."""
    safe = _sanitize_cost_matrix(cost_matrix)
    n_rows, n_cols = safe.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if _scipy_lsa is not None:
        r_ind, c_ind = _scipy_lsa(safe)
        return r_ind.astype(np.int64), c_ind.astype(np.int64)
    return _kuhn_munkres_python(safe)


def match_with_gate(
    cost_matrix: np.ndarray,
    max_cost: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Assign rows to columns via Hungarian matching, rejecting costs above ``max_cost``."""
    arr = np.asarray(cost_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D cost matrix, got shape {arr.shape}")
    n_rows, n_cols = arr.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    row_ind, col_ind = linear_sum_assignment(arr)
    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()

    for r_i, c_i in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if math.isfinite(arr[r_i, c_i]) and arr[r_i, c_i] <= max_cost + 1e-12:
            matches.append((r_i, c_i))
            matched_rows.add(r_i)
            matched_cols.add(c_i)

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols

