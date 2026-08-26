"""Render result JSON into the paper's tables (Markdown and LaTeX)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import config as C

# Row order and display names, matching Table II.
CLS_ROWS = [
    ("logreg", "LogReg", False),
    ("xgboost", "XGBoost", False),
    ("lightgbm", "LightGBM", False),
    ("catboost", "CatBoost", False),
    ("tabpfn", "TabPFN", False),
    ("knn", "kNN", False),
    ("fomo_zero", "FoMo-Zero", True),
    ("fomo_gda", "FoMo-GDA", True),
    ("fomo_tip_adapter", "FoMo-TipAdapter", True),
    ("fomo_timo", "FoMo-TIMO", True),
    ("fomo_pairwise", "FoMo-Pairwise", True),
]

REG_ROWS = [
    ("ridge", "Ridge", False),
    ("xgboost", "XGBoost", False),
    ("lightgbm", "LightGBM", False),
    ("catboost", "CatBoost", False),
    ("tabpfn", "TabPFN", False),
    ("knn", "kNN", False),
    ("fomo_pairwise", "FoMo-Pairwise", True),
]

# Methods that only have a K=0 entry, and methods that have no K=0 entry.
_ZERO_ONLY = {"fomo_zero"}
_NO_ZERO = {"logreg", "xgboost", "lightgbm", "catboost", "tabpfn", "knn",
            "ridge", "fomo_gda", "fomo_tip_adapter", "fomo_timo"}


def _cell(task_res: dict, key: str, k: Optional[int], metric: str):
    """Look up one (method, K) cell; returns (mean, std) or None if absent."""
    if k == 0:
        if key in _NO_ZERO:
            return None
        name = "fomo_zero" if key == "fomo_zero" else f"{key}_zero"
    else:
        if key in _ZERO_ONLY:
            return None
        name = f"{key}_k{k}"
    entry = task_res.get(name)
    if not entry or metric not in entry:
        return None
    value = entry[metric]
    # K=0 classification is a single deterministic pass, so it is stored as a
    # bare float; everything averaged over seeds is a {"mean", "std"} dict.
    m, s = (value["mean"], value["std"]) if isinstance(value, dict) else (value, 0.0)
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return None
    return m, s


def _best_per_k(task_res: dict, rows: List[tuple], metric: str,
                k_values: List[int], higher_is_better: bool) -> Dict[int, float]:
    best: Dict[int, float] = {}
    for k in k_values:
        vals = [c[0] for key, _, _ in rows
                for c in [_cell(task_res, key, k, metric)] if c is not None]
        if vals:
            best[k] = max(vals) if higher_is_better else min(vals)
    return best


def markdown_table(
    task_res: dict,
    rows: List[tuple],
    metric: str,
    k_values: List[int],
    title: str,
    higher_is_better: bool = True,
) -> str:
    """One Markdown table; the best mean in each column is bolded."""
    best = _best_per_k(task_res, rows, metric, k_values, higher_is_better)
    lines = [f"**{title}**", "",
             "| Method | " + " | ".join(f"K={k}" for k in k_values) + " |",
             "|---" * (len(k_values) + 1) + "|"]
    for key, label, is_fomo in rows:
        cells = []
        for k in k_values:
            c = _cell(task_res, key, k, metric)
            if c is None:
                cells.append("—")
                continue
            txt = f"{c[0]:.3f} ± {c[1]:.3f}" if k > 0 else f"{c[0]:.3f}"
            if k in best and abs(c[0] - best[k]) < 1e-9:
                txt = f"**{txt}**"
            cells.append(txt)
        lines.append(f"| {'**' + label + '**' if is_fomo else label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _latex_cell(mean: float, std: float, k: int) -> str:
    """Format as the paper does: $0.638_{.000}$, std shown without its leading 0."""
    std_txt = f"{std:.3f}"[1:] if std < 1 else f"{std:.3f}"
    return f"${mean:.3f}_{{{std_txt}}}$" if k > 0 else f"${mean:.3f}_{{.000}}$"


def latex_table(
    task_res: dict,
    rows: List[tuple],
    metric: str,
    k_values: List[int],
    higher_is_better: bool = True,
) -> str:
    """Table body rows in the paper's LaTeX form, ready to paste."""
    best = _best_per_k(task_res, rows, metric, k_values, higher_is_better)
    out = []
    for key, label, _ in rows:
        cells = []
        for k in k_values:
            c = _cell(task_res, key, k, metric)
            if c is None:
                cells.append("---")
                continue
            body = _latex_cell(c[0], c[1], k)
            if k in best and abs(c[0] - best[k]) < 1e-9:
                body = body.replace(f"{c[0]:.3f}", f"\\mathbf{{{c[0]:.3f}}}", 1)
            cells.append(body)
        out.append(f"{label:<18} & " + " & ".join(cells) + r" \\")
    return "\n".join(out)


def render_report(results_path: Path, out_path: Optional[Path] = None) -> str:
    """Full Markdown report for a results JSON produced by scripts/evaluate.py."""
    results = json.loads(Path(results_path).read_text())
    k_cls = [0] + [k for k in C.PAPER_K_SHOTS]
    parts = ["# FoMo — LendingClub results", ""]

    titles = {
        "loan_default": "(a) Loan Default Classification — AUC-ROC",
        "high_int_rate": "(b) High Interest Rate Classification — AUC-ROC",
        "int_rate_3class": "(c) Interest Rate 3-class — AUC-ROC (macro OVR)",
    }
    for task, title in titles.items():
        if task in results.get("classification", {}):
            parts.append(markdown_table(
                results["classification"][task], CLS_ROWS, "auc", k_cls, title))
            parts.append("")

    if "regression" in results:
        reg = results["regression"]
        parts.append(markdown_table(
            reg, REG_ROWS, "spearman", k_cls,
            "(d) Interest Rate Regression — Spearman rho", higher_is_better=True))
        parts.append("")
        parts.append(markdown_table(
            reg, REG_ROWS, "mae", k_cls,
            "(e) Interest Rate Regression — MAE", higher_is_better=False))
        parts.append("")

    report = "\n".join(parts)
    if out_path:
        Path(out_path).write_text(report)
        print(f"  wrote {out_path}")
    return report
