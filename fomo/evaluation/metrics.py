"""Metrics and a timing/allocation tracker.

Classification is scored by AUC-ROC (macro one-vs-rest when C > 2), with average
precision and the KS statistic recorded alongside for the binary tasks.
Regression is scored by Spearman rho, MAE and RMSE. Rho is the headline number
because the language anchors fix the *ordering* directly and the mapping back to
the target scale is a separate two-point calibration.
"""

from __future__ import annotations

import os
import time
import tracemalloc

import numpy as np
from scipy import stats


class PerfTracker:
    """Context manager that records wall-clock time and peak Python-heap allocation.

    Usage::

        with PerfTracker() as perf:
            result = method.fit_predict(...)
        print(perf.elapsed_s, perf.peak_memory_mb)

    Notes
    -----
    tracemalloc tracks Python-level allocations (including numpy arrays allocated
    via Python). Large C-level buffers allocated outside CPython's memory manager
    are *not* counted — treat ``peak_memory_mb`` as a lower bound on true RSS delta.
    All calls in the hot loop are sequential, so nesting is safe.
    """

    # tracemalloc roughly halves throughput on allocation-heavy code, and peak
    # memory is only needed for the deployment-efficiency table. Timing is always
    # recorded; set FOMO_TRACK_MEMORY=1 to also measure allocation.
    TRACK_MEMORY = os.environ.get("FOMO_TRACK_MEMORY", "0") not in ("0", "", "false", "False")

    def __enter__(self) -> "PerfTracker":
        if self.TRACK_MEMORY:
            tracemalloc.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        self.elapsed_s: float = time.perf_counter() - self._t0
        if self.TRACK_MEMORY:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.peak_memory_mb: float = peak / 1024 ** 2
        else:
            self.peak_memory_mb: float = float("nan")


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def roc_auc_multiclass(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Macro-averaged OVR AUC for C>2 classes. y_score: (N, C) probability matrix."""
    from sklearn.metrics import roc_auc_score
    classes = np.unique(y_true)
    if len(classes) < 2:
        return float("nan")
    # Only pass columns for classes actually present in y_true
    present = sorted(classes.tolist())
    try:
        score_subset = y_score[:, present].astype(float)
        # Renormalize so rows sum to 1 (required by sklearn when a class is absent from y_true).
        # Rows that sum to 0 (kNN put all mass on absent classes) get uniform probability —
        # the least informative assignment, preserving sklearn's row-sum constraint.
        row_sums = score_subset.sum(axis=1, keepdims=True)
        zero_mask = row_sums.flatten() == 0
        score_subset = score_subset / np.where(row_sums == 0, 1.0, row_sums)
        if zero_mask.any():
            score_subset[zero_mask] = 1.0 / len(present)
        return float(roc_auc_score(y_true, score_subset,
                                   multi_class="ovr", average="macro",
                                   labels=present))
    except Exception:
        return float("nan")


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """KS statistic: max separation between positive and negative CDFs."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(stats.ks_2samp(pos, neg).statistic)


def spearman_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation (for regression tasks)."""
    r, _ = stats.spearmanr(y_true, y_pred)
    return float(r)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict:
    if np.ndim(y_score) == 2:
        # Multi-class: (N, C) probability matrix — use macro OVR AUC; AP/KS undefined
        return {
            "auc": roc_auc_multiclass(y_true, y_score),
            "ap":  float("nan"),
            "ks":  float("nan"),
        }
    return {
        "auc":  roc_auc(y_true, y_score),
        "ap":   average_precision(y_true, y_score),
        "ks":   ks_statistic(y_true, y_score),
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    return {
        "spearman": spearman_r(y_true, y_pred),
        "mae":      mae(y_true, y_pred),
        "rmse":     rmse(y_true, y_pred),
    }
