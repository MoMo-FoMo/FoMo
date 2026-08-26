"""Competitor baselines for the LendingClub K-shot tables.

Every baseline receives the same K labelled examples as the FoMo few-shot
methods and the same raw 75-dimensional feature matrix. None of them get the
contrastive pretraining, which is the comparison the tables are making.

Classification: LogReg, XGBoost, LightGBM, CatBoost, TabPFN, kNN.
The regression baselines are thin wrappers around the same libraries and live
in ``fomo/evaluate.py`` next to the loop that uses them.

TabLLM is not implemented here: its Table II row comes from a separate T0-3B
serialisation pipeline. See docs/REPRODUCIBILITY.md.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


# ── LogReg ───────────────────────────────────────────────────────────────────

class LogRegBaseline:
    """Logistic Regression with L2 regularisation, C tuned via LOO on support."""

    name = "logreg"

    def __init__(self, Cs: Optional[List[float]] = None):
        self.Cs = Cs or [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    def fit_predict(
        self,
        support_embs: np.ndarray,
        support_labels: np.ndarray,
        query_embs: np.ndarray,
    ) -> np.ndarray:
        from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
        labels = np.array(support_labels)
        min_class = int(min((labels == c).sum() for c in np.unique(labels)))
        if min_class < 2:
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        else:
            clf = LogisticRegressionCV(Cs=self.Cs, cv=min(5, min_class),
                                       max_iter=1000, random_state=42)
        clf.fit(support_embs, support_labels)
        return clf.predict_proba(query_embs)


# ── XGBoost ──────────────────────────────────────────────────────────────────

class XGBoostBaseline:
    name = "xgboost"

    def __init__(self):
        pass

    def fit_predict(
        self,
        support_embs: np.ndarray,
        support_labels: np.ndarray,
        query_embs: np.ndarray,
    ) -> np.ndarray:
        from xgboost import XGBClassifier
        clf = XGBClassifier(
            n_estimators=100, max_depth=4,
            use_label_encoder=False, eval_metric="logloss",
            verbosity=0, random_state=42,
        )
        clf.fit(support_embs, support_labels)
        return clf.predict_proba(query_embs)


# ── TabPFN ───────────────────────────────────────────────────────────────────

class TabPFNBaseline:
    name = "tabpfn"

    def __init__(self):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        self._clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2_5)

    def fit_predict(
        self,
        support_embs: np.ndarray,
        support_labels: np.ndarray,
        query_embs: np.ndarray,
    ) -> np.ndarray:
        self._clf.fit(support_embs, support_labels)
        return self._clf.predict_proba(query_embs)


# ── LightGBM ─────────────────────────────────────────────────────────────────

class LightGBMBaseline:
    name = "lightgbm"

    def fit_predict(
        self,
        support_embs: np.ndarray,
        support_labels: np.ndarray,
        query_embs: np.ndarray,
    ) -> np.ndarray:
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("LightGBM not installed: pip install lightgbm")
        import pandas as pd
        clf = lgb.LGBMClassifier(
            n_estimators=100, num_leaves=15, min_child_samples=1,
            verbose=-1, random_state=42,
        )
        X_sup = np.asarray(support_embs)
        X_qry = np.asarray(query_embs)
        cols  = [f"f{i}" for i in range(X_sup.shape[1])]
        clf.fit(pd.DataFrame(X_sup, columns=cols), support_labels)
        return clf.predict_proba(pd.DataFrame(X_qry, columns=cols))


# ── CatBoost ─────────────────────────────────────────────────────────────────

class CatBoostBaseline:
    name = "catboost"

    def fit_predict(
        self,
        support_embs: np.ndarray,
        support_labels: np.ndarray,
        query_embs: np.ndarray,
    ) -> np.ndarray:
        try:
            from catboost import CatBoostClassifier
        except ImportError:
            raise ImportError("CatBoost not installed: pip install catboost")
        clf = CatBoostClassifier(
            iterations=100, depth=4, learning_rate=0.1,
            verbose=0, random_seed=42,
        )
        clf.fit(support_embs, support_labels)
        return clf.predict_proba(query_embs)


# ── kNN ──────────────────────────────────────────────────────────────────────

class KNNBaseline:
    """Cosine k-NN over the raw feature matrix."""
    name = "knn"

    def __init__(self, k: int = 5):
        self.k = k

    def fit_predict(
        self,
        support_embs: np.ndarray,
        support_labels: np.ndarray,
        query_embs: np.ndarray,
    ) -> np.ndarray:
        from sklearn.neighbors import KNeighborsClassifier
        n_neighbors = min(self.k, len(support_labels))
        clf = KNeighborsClassifier(n_neighbors=n_neighbors, metric="cosine")
        clf.fit(support_embs, support_labels)
        return clf.predict_proba(query_embs)
