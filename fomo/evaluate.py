"""K-shot evaluation on LendingClub — the driver behind Table II.

Everything here runs on *frozen* embeddings. The encoder is called exactly twice
per run (once to embed the train split, once the test split) and never again;
each task and each K-shot setting is a cheap operation on those cached vectors.

Sampling protocol
-----------------
Classification support sets are drawn per class (K positives and K negatives),
so a K=4 run sees 8 labelled rows. Regression support sets are drawn uniformly,
since there are no classes to balance. Both use seeds
``SEED_BASE .. SEED_BASE + N_SEEDS - 1`` and report mean/std over them. Query
sets are the whole test split minus the support rows.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

import numpy as np
import torch

from . import config as C
from .evaluation.metrics import (
    PerfTracker, compute_classification_metrics, compute_regression_metrics,
)
from .fewshot import get_method
from .fewshot.baselines import (
    CatBoostBaseline, KNNBaseline, LightGBMBaseline, LogRegBaseline,
    TabPFNBaseline, XGBoostBaseline,
)
from .fewshot.pairwise import (
    FomoPairwiseClassifier, SupervisedPairwiseRanker, TextGuidedPairwiseRanker,
)
from .probes import PROBES, TARGET_CLASS

FOMO_METHODS = ["gda", "tip_adapter", "timo"]
CLS_BASELINES = ["logreg", "xgboost", "lightgbm", "catboost", "tabpfn", "knn"]
REG_BASELINES = ["ridge", "xgboost", "lightgbm", "catboost", "tabpfn", "knn"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_support(labels: np.ndarray, k: int, seed: int, n_classes: int = 2):
    """K labelled examples *per class*; the rest of the split is the query set."""
    rng = np.random.RandomState(seed)
    sup: list[int] = []
    for c in range(n_classes):
        idx = np.where(labels == c)[0]
        sup.extend(rng.choice(idx, size=min(k, len(idx)), replace=False).tolist())
    qry = [i for i in range(len(labels)) if i not in set(sup)]
    return np.array(sup), np.array(qry)


def sample_support_regression(n: int, k: int, seed: int):
    """Uniform K support rows for regression; query set is everything else."""
    rng = np.random.default_rng(seed)
    sup_idx = rng.choice(n, size=k, replace=False)
    sup_set = set(sup_idx.tolist())
    qry_idx = np.array([i for i in range(n) if i not in sup_set])
    return sup_idx, qry_idx


def agg(metrics_list: List[dict]) -> dict:
    """Mean/std across seeds, skipping NaN entries key by key."""
    result: dict = {}
    for key in metrics_list[0]:
        vals = [m[key] for m in metrics_list if not np.isnan(m.get(key, float("nan")))]
        result[key] = (
            {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            if vals else {"mean": float("nan"), "std": float("nan")}
        )
    return result


# ── Classification ───────────────────────────────────────────────────────────

def evaluate_classification(
    model,
    embs_test: torch.Tensor,
    embs_train: torch.Tensor,
    features_test: np.ndarray,
    features_train: np.ndarray,
    labels: Dict[str, np.ndarray],
    tasks: List[str],
    device: str = "cpu",
    k_shots: Optional[List[int]] = None,
    include_baselines: bool = True,
) -> dict:
    k_shots = k_shots or C.K_SHOTS
    results: dict = {}

    for task in tasks:
        probe_texts = PROBES[task]
        y = labels[task]
        n_classes = len(probe_texts)
        target_class = TARGET_CLASS.get(task, 1)
        balance = (f"pos={y.mean():.1%}" if n_classes == 2
                   else "/".join(f"{(y == c).mean():.0%}" for c in range(n_classes)))
        print(f"\n  Task: {task}  (N={len(y)}, classes={n_classes}, {balance})")

        model_dev = model.to(device).eval()
        with torch.no_grad():
            probe_embs = model_dev.encode_texts(probe_texts).cpu()
        model.cpu()

        def scores_from_logits(logits: torch.Tensor):
            proba = torch.softmax(logits, dim=-1).detach().numpy()
            return proba if n_classes > 2 else proba[:, target_class]

        task_res: dict = {}
        task_perf: dict = {}

        # ── K=0 ───────────────────────────────────────────────────────────────
        with PerfTracker() as perf:
            zero_scores = scores_from_logits(embs_test.detach() @ probe_embs.detach().t())
        task_res["fomo_zero"] = compute_classification_metrics(y, zero_scores)
        task_perf["fomo_zero"] = {"time_s": perf.elapsed_s, "memory_mb": perf.peak_memory_mb}

        pairwise = FomoPairwiseClassifier(model, list(probe_texts), device=device)
        with PerfTracker() as perf:
            raw = pairwise.fit_zero_shot(embs_train, n_synthetic=C.N_SYNTHETIC_PAIRS).predict_proba(embs_test)
        zs = raw if n_classes > 2 else (raw[:, target_class] if raw.ndim == 2 else raw)
        task_res["fomo_pairwise_zero"] = compute_classification_metrics(y, zs)
        task_perf["fomo_pairwise_zero"] = {"time_s": perf.elapsed_s, "memory_mb": perf.peak_memory_mb}
        print(f"    FoMo-Zero      AUC={task_res['fomo_zero']['auc']:.4f}")
        print(f"    FoMo-Pairwise  AUC={task_res['fomo_pairwise_zero']['auc']:.4f}  (K=0)")

        # ── K >= 1 ────────────────────────────────────────────────────────────
        tabpfn = TabPFNBaseline() if include_baselines else None

        for k in k_shots:
            fomo_scores = {m: [] for m in FOMO_METHODS + ["pairwise"]}
            fomo_perf = {m: [] for m in fomo_scores}
            base_scores: dict = {b: [] for b in CLS_BASELINES} if include_baselines else {}
            base_perf: dict = {b: [] for b in CLS_BASELINES} if include_baselines else {}

            for seed in range(C.SEED_BASE, C.SEED_BASE + C.N_SEEDS):
                sup_idx, qry_idx = sample_support(y, k, seed, n_classes=n_classes)
                sup_embs, qry_embs = embs_test[sup_idx], embs_test[qry_idx]
                sup_labels = y[sup_idx].tolist()
                qry_labels = y[qry_idx]
                clip_logits = qry_embs @ probe_embs.t()

                with PerfTracker() as perf:
                    raw = pairwise.fit_predict(
                        sup_embs, sup_labels, embs_train, qry_embs,
                        n_synthetic=C.N_SYNTHETIC_PAIRS,
                        supervised_weight=C.SUPERVISED_PAIR_WEIGHT,
                        seed=seed,
                    )
                s = raw if n_classes > 2 else (raw[:, target_class] if raw.ndim == 2 else raw)
                fomo_scores["pairwise"].append(compute_classification_metrics(qry_labels, s))
                fomo_perf["pairwise"].append({"time_s": perf.elapsed_s, "memory_mb": perf.peak_memory_mb})

                for name in FOMO_METHODS:
                    with PerfTracker() as perf:
                        predictor = get_method(name).adapt(
                            sup_embs, sup_labels, probe_embs, n_classes, target_class)
                        logits = predictor.predict(qry_embs, clip_logits)
                    fomo_scores[name].append(
                        compute_classification_metrics(qry_labels, scores_from_logits(logits)))
                    fomo_perf[name].append({"time_s": perf.elapsed_s, "memory_mb": perf.peak_memory_mb})

                if not include_baselines:
                    continue

                raw_sup, raw_qry = features_test[sup_idx], features_test[qry_idx]
                sl = y[sup_idx]
                for name, clf in [
                    ("logreg", LogRegBaseline()),
                    ("xgboost", XGBoostBaseline()),
                    ("lightgbm", LightGBMBaseline()),
                    ("catboost", CatBoostBaseline()),
                    ("tabpfn", tabpfn),
                    ("knn", KNNBaseline()),
                ]:
                    try:
                        with PerfTracker() as perf:
                            proba = clf.fit_predict(raw_sup, sl, raw_qry)
                        bl = proba if n_classes > 2 else proba[:, 1]
                        base_scores[name].append(compute_classification_metrics(qry_labels, bl))
                        base_perf[name].append({"time_s": perf.elapsed_s, "memory_mb": perf.peak_memory_mb})
                    except Exception as e:  # noqa: BLE001 — a failed seed is dropped, not fatal
                        print(f"    [warn] {name} K={k} seed={seed}: {e}")
                        base_scores[name].append(None)
                        base_perf[name].append(None)

            for name, metrics in fomo_scores.items():
                task_res[f"fomo_{name}_k{k}"] = agg(metrics)
                task_perf[f"fomo_{name}_k{k}"] = agg(fomo_perf[name])
            for name, store in base_scores.items():
                valid = [m for m in store if m is not None]
                if valid:
                    task_res[f"{name}_k{k}"] = agg(valid)
                valid_perf = [p for p in base_perf[name] if p is not None]
                if valid_perf:
                    task_perf[f"{name}_k{k}"] = agg(valid_perf)

            row = "  ".join(f"K={k}:{task_res[f'fomo_{m}_k{k}']['auc']['mean']:.4f}"
                            for m in ["pairwise"])
            print(f"    {row}")

        task_res["_perf"] = task_perf
        results[task] = task_res

    return results


# ── Regression ───────────────────────────────────────────────────────────────

def evaluate_regression(
    model,
    embs_test: torch.Tensor,
    embs_train: torch.Tensor,
    features_test: np.ndarray,
    features_train: np.ndarray,
    y_true: np.ndarray,
    device: str = "cpu",
    k_shots: Optional[List[int]] = None,
    include_baselines: bool = True,
) -> dict:
    """Interest-rate regression. Targets are on the preprocessed [0, 1] scale."""
    k_shots = k_shots or C.K_SHOTS
    low_text, high_text = PROBES["int_rate"]
    results: dict = {}

    # ── K=0: ranking induced purely by the two anchor texts ───────────────────
    tgpr = TextGuidedPairwiseRanker(model, high_text, low_text, device=device,
                                    y_high=C.Y_HIGH, y_low=C.Y_LOW)
    zs = [compute_regression_metrics(y_true, tgpr.fit_predict(embs_train, embs_test, seed=s))
          for s in range(C.SEED_BASE, C.SEED_BASE + C.N_SEEDS)]
    results["fomo_pairwise_zero"] = agg(zs)
    print(f"    FoMo-Pairwise  rho={results['fomo_pairwise_zero']['spearman']['mean']:.4f} "
          f"MAE={results['fomo_pairwise_zero']['mae']['mean']:.4f}  (K=0)")

    # ── K >= 1 ────────────────────────────────────────────────────────────────
    for k in k_shots:
        fomo_metrics: list = []
        base_metrics: dict = {b: [] for b in REG_BASELINES} if include_baselines else {}

        for seed in range(C.SEED_BASE, C.SEED_BASE + C.N_SEEDS):
            sup_idx, qry_idx = sample_support_regression(len(y_true), k, seed)
            sup_e, qry_e = embs_test[sup_idx], embs_test[qry_idx]
            sup_y, qry_y = y_true[sup_idx], y_true[qry_idx]

            ranker = SupervisedPairwiseRanker(model, high_text, low_text, device=device,
                                              y_high=C.Y_HIGH, y_low=C.Y_LOW)
            fomo_metrics.append(compute_regression_metrics(
                qry_y,
                ranker.fit_predict(sup_e, sup_y, embs_train, qry_e,
                                   residual_ridge_at=C.RESIDUAL_RIDGE_AT,
                                   n_synthetic=C.N_SYNTHETIC_PAIRS,
                                   supervised_weight=C.SUPERVISED_PAIR_WEIGHT,
                                   seed=seed)))

            if not include_baselines:
                continue
            for name, pred in _regression_baseline_preds(
                    features_test, sup_idx, qry_idx, sup_y).items():
                base_metrics[name].append(
                    compute_regression_metrics(qry_y, pred) if pred is not None else None)

        results[f"fomo_pairwise_k{k}"] = agg(fomo_metrics)
        for name, store in base_metrics.items():
            valid = [m for m in store if m is not None]
            if valid:
                results[f"{name}_k{k}"] = agg(valid)

        r = results[f"fomo_pairwise_k{k}"]
        print(f"    K={k:2d}  FoMo-Pairwise rho={r['spearman']['mean']:.4f} MAE={r['mae']['mean']:.4f}")

    return results


def _regression_baseline_preds(features, sup_idx, qry_idx, sup_y) -> dict:
    """Fit every regression baseline on one (K, seed) draw of raw features."""
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_sup = scaler.fit_transform(features[sup_idx])
    X_qry = scaler.transform(features[qry_idx])
    preds: dict = {}

    preds["ridge"] = Ridge(alpha=1.0).fit(X_sup, sup_y).predict(X_qry)
    preds["knn"] = (KNeighborsRegressor(n_neighbors=max(1, min(5, len(sup_idx) - 1)))
                    .fit(X_sup, sup_y).predict(X_qry))

    from xgboost import XGBRegressor
    preds["xgboost"] = (XGBRegressor(n_estimators=100, max_depth=4, verbosity=0, random_state=42)
                        .fit(X_sup, sup_y).predict(X_qry))

    try:
        from lightgbm import LGBMRegressor
        preds["lightgbm"] = (LGBMRegressor(n_estimators=100, max_depth=4, min_child_samples=1,
                                           random_state=42, verbose=-1)
                             .fit(X_sup, sup_y).predict(X_qry))
    except Exception:  # noqa: BLE001
        preds["lightgbm"] = None

    try:
        from catboost import CatBoostRegressor
        preds["catboost"] = (CatBoostRegressor(iterations=100, depth=4, random_seed=42, verbose=0)
                             .fit(X_sup, sup_y).predict(X_qry))
    except Exception:  # noqa: BLE001
        preds["catboost"] = None

    try:
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        reg = TabPFNRegressor.create_default_for_version(ModelVersion.V2_5)
        reg.fit(X_sup, sup_y)
        preds["tabpfn"] = reg.predict(X_qry)
    except Exception:  # noqa: BLE001
        preds["tabpfn"] = None


    return preds
