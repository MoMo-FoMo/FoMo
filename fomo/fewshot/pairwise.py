"""FoMo-Pairwise — text-guided pairwise ranking on frozen embeddings.

Section III-D of the paper. The shared idea across classification and
regression: a language probe induces a *ranking* over instances even with no
labels at all, so we can manufacture pairwise preferences from probe similarity
and fit a Bradley-Terry ranker on the difference vectors ``u_i - u_j``. Labelled
pairs, when available, enter the same objective at a higher weight.

    P(i > j) = sigmoid(w . (u_i - u_j))

``TextGuidedPairwiseRanker``
    K=0. Every pair label comes from probe similarity — no labels used.

``SupervisedPairwiseRanker``
    K>=1 regression. C(K,2) true pairs at weight ``alpha_ij`` alongside the
    synthetic pairs, then a two-stage calibration back onto the target scale.

``FomoPairwiseClassifier``
    Classification. Binary uses one-vs-rest Bradley-Terry; C>2 switches to a
    text-warm-start multi-class ridge, since a ranker per class stops being the
    natural fit once the label space is not an ordering.

Adapted from the FoMo research codebase; numerics are unchanged.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from ..models.clip_model import MyCLIP


# ── pair construction ────────────────────────────────────────────────────────

def _sample_pairs(N: int, max_pairs: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Random (i, j) index pairs with i != j, at most ``max_pairs`` of them.

    Below the cutoff we just take every pair; above it, oversample and filter,
    which is far cheaper than materialising the full upper triangle.
    """
    rng = np.random.default_rng(seed)
    if N * (N - 1) // 2 <= max_pairs:
        return np.triu_indices(N, k=1)
    i = rng.integers(0, N, size=max_pairs + 2048)
    j = rng.integers(0, N, size=max_pairs + 2048)
    mask = i != j
    return i[mask][:max_pairs], j[mask][:max_pairs]


def _pairs_from_values(
    embs: np.ndarray,
    values: np.ndarray,
    max_pairs: int = 50_000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Supervised pairs from labelled (embedding, target) examples.

    Weight is the normalised target gap, so pairs that are far apart in the
    target constrain the ranker more than near-ties do.
    """
    i, j = _sample_pairs(len(embs), max_pairs, seed)
    diff = embs[i] - embs[j]
    y_diff = values[i] - values[j]
    labels = (y_diff > 0).astype(np.float32)
    weights = np.abs(y_diff)
    if weights.max() > 0:
        weights /= weights.max()
    return diff, labels, weights + 1e-6


def _pairs_from_anchors(
    embs: np.ndarray,
    t_high: np.ndarray,
    t_low: Optional[np.ndarray],
    max_pairs: int = 50_000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic pairs whose labels come from probe similarity — no supervision.

    h(u) = cos(u, t_high) - cos(u, t_low), and pair (i, j) is labelled 1 when
    h(u_i) > h(u_j). Weight is the normalised margin |h(u_i) - h(u_j)|.
    """
    score = embs @ t_high
    if t_low is not None:
        score = score - embs @ t_low
    i, j = _sample_pairs(len(embs), max_pairs, seed)
    diff = embs[i] - embs[j]
    s_diff = score[i] - score[j]
    labels = (s_diff > 0).astype(np.float32)
    weights = np.abs(s_diff)
    if weights.max() > 0:
        weights /= weights.max()
    return diff, labels, weights + 1e-6


def _fit_bradley_terry(
    diff: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    ridge_alpha: float = 1.0,
) -> np.ndarray:
    """Weighted logistic regression on difference vectors, no intercept.

    Returns w such that score(u) = w . u reproduces the learned ordering.
    """
    clf = LogisticRegression(
        C=1.0 / max(ridge_alpha, 1e-9),
        fit_intercept=False,
        max_iter=2000,
        solver="lbfgs",
    )
    clf.fit(diff, labels, sample_weight=weights)
    return clf.coef_.flatten()


def _anchor_calibrate(
    w: np.ndarray,
    t_high: np.ndarray,
    t_low: Optional[np.ndarray],
    y_high: float,
    y_low: float,
    raw_scores: np.ndarray,
) -> np.ndarray:
    """Map ranking scores onto the target scale using the two anchor texts.

    The anchors have known approximate target values, so scoring the anchor
    embeddings themselves gives two (score, value) points and hence an affine
    map. Rank correlation is untouched; MAE/RMSE become meaningful at K=0.
    """
    s_high = float(t_high @ w)
    s_low = float((t_low if t_low is not None else np.zeros_like(t_high)) @ w)
    denom = s_high - s_low
    if abs(denom) < 1e-6:  # anchors indistinguishable — no usable scale
        return raw_scores
    a = (y_high - y_low) / denom
    b = y_high - a * s_high
    return a * raw_scores + b


def _fit_temperature(scores: np.ndarray, labels: np.ndarray) -> float:
    """Grid-search softmax temperature minimising cross-entropy on the support set."""
    best_tau, best_loss = 0.1, float("inf")
    n = len(labels)
    for tau in np.logspace(-2, 0, 40):
        logits = scores / tau
        logits = logits - logits.max(axis=1, keepdims=True)
        log_sum = np.log(np.exp(logits).sum(axis=1))
        loss = -(logits[np.arange(n), labels] - log_sum).mean()
        if loss < best_loss:
            best_loss, best_tau = loss, float(tau)
    return best_tau


# ── Text-warm-start multi-class ridge (C > 2) ────────────────────────────────

_TWSR_ALPHA_GRID: np.ndarray = np.logspace(-2, 3, 20).astype(np.float32)


def _twsr_fit(
    sup_u: np.ndarray,
    sup_y: np.ndarray,
    t_classes: np.ndarray,
    ridge_alpha: float = 1.0,
) -> np.ndarray:
    """Minimise sum_c [ ||y_c - U w_c||^2 + lambda ||w_c - t_c||^2 ].

    Solved in the K x K dual, which is cheap because K << D:
        w_c = t_c + U^T a_c,  a_c = (U U^T + lambda I)^{-1} (y_c - U t_c)

    The probe embedding is the prior mean rather than zero, so as lambda grows
    the classifier falls back to pure zero-shot instead of to nothing.
    """
    K = len(sup_y)
    C, _ = t_classes.shape
    K_mat = sup_u @ sup_u.T + ridge_alpha * np.eye(K)
    K_inv = np.linalg.inv(K_mat)
    Y = np.zeros((C, K), dtype=np.float32)
    Y[sup_y, np.arange(K)] = 1.0
    residuals = Y - (t_classes @ sup_u.T)
    alphas = K_inv @ residuals.T
    return (t_classes + alphas.T @ sup_u).astype(np.float32)


def _twsr_loocv(
    sup_u: np.ndarray,
    sup_y: np.ndarray,
    t_classes: np.ndarray,
    alpha_grid: np.ndarray = _TWSR_ALPHA_GRID,
) -> float:
    """Pick lambda by exact leave-one-out accuracy on the support set."""
    K = len(sup_y)
    best_alpha, best_acc = float(alpha_grid[len(alpha_grid) // 2]), -1.0
    for alpha in alpha_grid:
        correct = 0
        for k in range(K):
            mask = np.arange(K) != k
            W_k = _twsr_fit(sup_u[mask], sup_y[mask], t_classes, float(alpha))
            correct += int((sup_u[k] @ W_k.T).argmax() == int(sup_y[k]))
        acc = correct / K
        if acc > best_acc:
            best_acc, best_alpha = acc, float(alpha)
    return best_alpha


# ── Regression ───────────────────────────────────────────────────────────────

class TextGuidedPairwiseRanker:
    """Zero-shot ranking: Bradley-Terry on probe-derived synthetic pairs.

    Uses no labelled examples whatsoever. If ``y_high``/``y_low`` are given, the
    scores are calibrated onto the target scale via the anchor embeddings.
    """

    def __init__(
        self,
        model: MyCLIP,
        high_anchor_text: str,
        low_anchor_text: Optional[str] = None,
        device: str = "cpu",
        y_high: Optional[float] = None,
        y_low: Optional[float] = None,
    ):
        model = model.to(device).eval()
        with torch.no_grad():
            texts = [high_anchor_text] + ([low_anchor_text] if low_anchor_text else [])
            embs = model.encode_texts(texts).cpu().numpy()
        self.t_high = embs[0]
        self.t_low = embs[1] if low_anchor_text else None
        self.y_high = y_high
        self.y_low = y_low
        self.w: Optional[np.ndarray] = None

    def fit(
        self,
        train_embs: torch.Tensor,
        ridge_alpha: float = 1.0,
        max_pairs: int = 10_000,
        seed: int = 0,
    ) -> "TextGuidedPairwiseRanker":
        U = train_embs.numpy().astype(np.float32)
        diff, labels, weights = _pairs_from_anchors(U, self.t_high, self.t_low, max_pairs, seed)
        self.w = _fit_bradley_terry(diff, labels, weights, ridge_alpha)
        return self

    def predict(self, query_embs: torch.Tensor, calibrate: bool = True) -> np.ndarray:
        assert self.w is not None, "call fit() before predict()"
        raw = query_embs.numpy().astype(np.float32) @ self.w
        if calibrate and self.y_high is not None and self.y_low is not None:
            return _anchor_calibrate(self.w, self.t_high, self.t_low,
                                     self.y_high, self.y_low, raw)
        return raw

    def fit_predict(
        self,
        train_embs: torch.Tensor,
        query_embs: torch.Tensor,
        ridge_alpha: float = 1.0,
        max_pairs: int = 50_000,
        seed: int = 0,
        calibrate: bool = True,
    ) -> np.ndarray:
        return self.fit(train_embs, ridge_alpha, max_pairs, seed).predict(query_embs, calibrate)


class SupervisedPairwiseRanker:
    """Few-shot regression: true pairs from K labels + probe-guided synthetic pairs.

    Supervised pairs carry weight ``supervised_weight`` so real labels dominate
    once K is large, while the synthetic pairs keep the solution well-posed when
    C(K,2) is a handful of constraints in 768 dimensions.
    """

    def __init__(
        self,
        model: MyCLIP,
        high_anchor_text: str,
        low_anchor_text: Optional[str] = None,
        device: str = "cpu",
        y_high: Optional[float] = None,
        y_low: Optional[float] = None,
    ):
        model = model.to(device).eval()
        with torch.no_grad():
            texts = [high_anchor_text] + ([low_anchor_text] if low_anchor_text else [])
            embs = model.encode_texts(texts).cpu().numpy()
        self.t_high = embs[0]
        self.t_low = embs[1] if low_anchor_text else None
        self.y_high = y_high
        self.y_low = y_low
        self.w: Optional[np.ndarray] = None

    def fit(
        self,
        support_embs: torch.Tensor,
        support_values: np.ndarray,
        train_embs: torch.Tensor,
        ridge_alpha: float = 1.0,
        n_synthetic: int = 10_000,
        supervised_weight: float = 10.0,
        seed: int = 0,
    ) -> "SupervisedPairwiseRanker":
        sup_u = support_embs.numpy().astype(np.float32)
        sup_y = np.array(support_values, dtype=np.float32)
        trn_u = train_embs.numpy().astype(np.float32)

        all_diff, all_labels, all_weights = [], [], []
        if len(sup_u) >= 2:
            d, l, w = _pairs_from_values(sup_u, sup_y, seed=seed)
            all_diff.append(d)
            all_labels.append(l)
            all_weights.append(w * supervised_weight)

        d, l, w = _pairs_from_anchors(trn_u, self.t_high, self.t_low, n_synthetic, seed)
        all_diff.append(d)
        all_labels.append(l)
        all_weights.append(w)

        self.w = _fit_bradley_terry(
            np.concatenate(all_diff),
            np.concatenate(all_labels),
            np.concatenate(all_weights),
            ridge_alpha,
        )
        return self

    def predict(self, query_embs: torch.Tensor) -> np.ndarray:
        assert self.w is not None, "call fit() before predict()"
        return query_embs.numpy().astype(np.float32) @ self.w

    def fit_predict(
        self,
        support_embs: torch.Tensor,
        support_values: np.ndarray,
        train_embs: torch.Tensor,
        query_embs: torch.Tensor,
        calibrate: bool = True,
        residual_ridge_at: Optional[int] = 8,
        **kwargs,
    ) -> np.ndarray:
        """Fit, then map ranking scores back to target values.

        Stage 1 is the anchor calibration, which is available at any K including
        zero. Stage 2 fits a ridge on the *residuals* of stage 1 over the K
        labelled points, but only once ``K >= residual_ridge_at`` (K_r in the
        paper). Below that threshold the prediction is exactly stage 1, which is
        what keeps the small-K behaviour identical to zero-shot rather than
        letting an underdetermined 768-dim ridge destroy it.
        """
        self.fit(support_embs, support_values, train_embs, **kwargs)
        qry_scores = self.predict(query_embs)
        if not calibrate:
            return qry_scores

        K = len(support_embs)
        has_anchor = self.y_high is not None and self.y_low is not None

        if has_anchor:
            y_pred = _anchor_calibrate(self.w, self.t_high, self.t_low,
                                       self.y_high, self.y_low, qry_scores)
        elif K >= 2:
            # No anchors: fall back to OLS on the scalar score.
            sup_scores = self.predict(support_embs)
            A = np.stack([sup_scores, np.ones(K)], axis=1)
            ab = np.linalg.lstsq(A, np.array(support_values, dtype=np.float32), rcond=None)[0]
            y_pred = ab[0] * qry_scores + ab[1]
        else:
            return qry_scores

        if residual_ridge_at is not None and K >= residual_ridge_at:
            from sklearn.linear_model import RidgeCV

            sup_scores = self.predict(support_embs)
            if has_anchor:
                sup_cal = _anchor_calibrate(self.w, self.t_high, self.t_low,
                                            self.y_high, self.y_low, sup_scores)
            else:
                sup_cal = ab[0] * sup_scores + ab[1]
            sup_resid = np.array(support_values, dtype=np.float64) - sup_cal.astype(np.float64)
            clf = RidgeCV(alphas=np.logspace(-3, 3, 25), fit_intercept=False)
            clf.fit(support_embs.numpy().astype(np.float64), sup_resid)
            y_pred = y_pred + (query_embs.numpy().astype(np.float64) @ clf.coef_).astype(y_pred.dtype)

        return y_pred


# ── Classification ───────────────────────────────────────────────────────────

class FomoPairwiseClassifier:
    """FoMo-Pairwise for classification.

    C = 2 — one-vs-rest Bradley-Terry. For each class c the positive anchor is
    ``t_c`` and the negative anchor is the mean of the other class probes, so
    ``score_c(u) ~ sim(u, t_c) - sim(u, mean(t_others))``. Optimising a pairwise
    ranking objective targets AUC directly.

    C > 2 — text-warm-start multi-class ridge (see ``_twsr_fit``). A per-class
    ranker no longer matches the task once the labels are unordered, and the
    ridge finds a discriminant direction in the full embedding space while still
    shrinking toward the probe.
    """

    def __init__(self, model: MyCLIP, class_texts: List[str], device: str = "cpu"):
        model = model.to(device).eval()
        with torch.no_grad():
            self.t_classes: np.ndarray = model.encode_texts(list(class_texts)).cpu().numpy()
        self.n_classes: int = len(class_texts)
        self.ws: list = [None] * self.n_classes
        self.W_mc: Optional[np.ndarray] = None
        self.temperature: float = 0.1

    def _synthetic_pairs_for_class(self, trn_u, c: int, n_synthetic: int, seed: int):
        others = [i for i in range(self.n_classes) if i != c]
        t_pos = self.t_classes[c]
        t_neg = self.t_classes[others].mean(axis=0)
        return _pairs_from_anchors(trn_u, t_pos, t_neg, n_synthetic, seed)

    def fit_zero_shot(
        self,
        train_embs: torch.Tensor,
        ridge_alpha: float = 1.0,
        n_synthetic: int = 10_000,
        seed: int = 0,
    ) -> "FomoPairwiseClassifier":
        trn_u = train_embs.numpy().astype(np.float32)
        if self.n_classes == 2:
            for c in range(self.n_classes):
                d, l, w = self._synthetic_pairs_for_class(trn_u, c, n_synthetic, seed)
                self.ws[c] = _fit_bradley_terry(d, l, w, ridge_alpha)
        else:
            # Nothing to fit at K=0 in the multi-class branch: the probes are the classifier.
            self.W_mc = self.t_classes.copy()
            self.temperature = 0.1
        return self

    def fit(
        self,
        support_embs: torch.Tensor,
        support_labels,
        train_embs: torch.Tensor,
        ridge_alpha: float = 1.0,
        n_synthetic: int = 10_000,
        supervised_weight: float = 10.0,
        seed: int = 0,
    ) -> "FomoPairwiseClassifier":
        sup_u = support_embs.numpy().astype(np.float32)
        sup_y = np.asarray(support_labels, dtype=np.int32)
        trn_u = train_embs.numpy().astype(np.float32)

        if self.n_classes == 2:
            for c in range(self.n_classes):
                all_diff, all_labels, all_weights = [], [], []
                c_idx = np.where(sup_y == c)[0]
                other_idx = np.where(sup_y != c)[0]
                if len(c_idx) > 0 and len(other_idx) > 0:
                    # Every (class-c, not-class-c) support pair is a known preference.
                    pi, ni = np.meshgrid(c_idx, other_idx, indexing="ij")
                    pi, ni = pi.ravel(), ni.ravel()
                    all_diff.append(sup_u[pi] - sup_u[ni])
                    all_labels.append(np.ones(len(pi), dtype=np.float32))
                    all_weights.append(np.full(len(pi), supervised_weight, dtype=np.float32))

                d, l, w = self._synthetic_pairs_for_class(trn_u, c, n_synthetic, seed)
                all_diff.append(d)
                all_labels.append(l)
                all_weights.append(w)

                self.ws[c] = _fit_bradley_terry(
                    np.concatenate(all_diff),
                    np.concatenate(all_labels),
                    np.concatenate(all_weights),
                    ridge_alpha,
                )
        else:
            K = len(sup_y)
            if K >= 2:
                alpha = _twsr_loocv(sup_u, sup_y, self.t_classes)
                self.W_mc = _twsr_fit(sup_u, sup_y, self.t_classes, alpha)
                self.temperature = _fit_temperature(sup_u @ self.W_mc.T, sup_y)
            else:
                # K=1 leaves nothing to cross-validate on; lean on the text prior.
                self.W_mc = _twsr_fit(sup_u, sup_y, self.t_classes, ridge_alpha=10.0)
                self.temperature = 0.1
        return self

    def predict_proba(self, query_embs: torch.Tensor) -> np.ndarray:
        """C=2 -> (N,) class-1 probability; C>2 -> (N, C) softmax matrix."""
        U = query_embs.numpy().astype(np.float32)
        if self.n_classes == 2:
            assert all(w is not None for w in self.ws), "call fit() or fit_zero_shot() first"
            scores = U @ np.stack(self.ws, axis=0).T
            return 1.0 / (1.0 + np.exp(-scores[:, 1]))
        assert self.W_mc is not None, "call fit() or fit_zero_shot() first"
        logits = (U @ self.W_mc.T) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / exp_l.sum(axis=1, keepdims=True)

    def fit_predict(
        self,
        support_embs: torch.Tensor,
        support_labels,
        train_embs: torch.Tensor,
        query_embs: torch.Tensor,
        **kwargs,
    ) -> np.ndarray:
        return self.fit(support_embs, support_labels, train_embs, **kwargs).predict_proba(query_embs)
