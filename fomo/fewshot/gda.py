"""Gaussian Discriminant Analysis on frozen embeddings.

Fits one Gaussian per class over the K support embeddings with a shared
covariance, giving LDA-style discriminant weights (W, b). The resulting logits
are blended into the zero-shot probe logits with a mixing weight alpha chosen on
the support set, so the probe still carries the prediction when K is too small
for the covariance estimate to be trustworthy.

After Wang et al., "A Hard-to-Beat Baseline for Training-Free CLIP-Based
Adaptation" (ICLR 2024), applied here to tabular embeddings.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .base import FewShotMethod, AdaptedPredictor, _auc_scores


class _GDAPredictor(AdaptedPredictor):
    def __init__(self, W: torch.Tensor, b: torch.Tensor, alpha: float):
        self.W = W          # (D, C)
        self.b = b          # (C,)
        self.alpha = alpha

    def predict(self, query_embs: torch.Tensor, clip_logits: torch.Tensor) -> torch.Tensor:
        gda_logits = query_embs.float() @ self.W + self.b  # (N, C)
        return clip_logits + self.alpha * gda_logits


class GDAMethod(FewShotMethod):
    """
    Gaussian Discriminant Analysis with α grid search.

    Fits per-class Gaussians on support, computes pooled-covariance LDA
    weights, then searches the mixing coefficient α that maximises AUC
    on the support set.
    """

    name = "gda"

    DEFAULT_ALPHA_LIST = [10 ** i for i in range(-4, 5)]

    def __init__(self, alpha_list: Optional[List[float]] = None, scoring: str = "softmax"):
        self.alpha_list = alpha_list or self.DEFAULT_ALPHA_LIST
        self.scoring = scoring

    def adapt(
        self,
        support_embs: torch.Tensor,
        support_labels: List[int],
        probe_embs: torch.Tensor,
        n_classes: int,
        target_class: int = 1,
    ) -> _GDAPredictor:
        W, b = self._fit(support_embs, support_labels, n_classes)
        alpha = self._search_alpha(support_embs, support_embs @ probe_embs.t(),
                                   W, b, support_labels, n_classes, self.scoring,
                                   target_class=target_class)
        return _GDAPredictor(W, b, alpha)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _fit(
        self,
        support_embs: torch.Tensor,
        support_labels: List[int],
        n_classes: int,
    ):
        embs = support_embs.float()
        labels = torch.tensor(support_labels, dtype=torch.long)
        D = embs.shape[1]

        # Class means (C, D)
        mus = torch.stack([
            embs[labels == c].mean(dim=0)
            if (labels == c).sum() > 0
            else torch.zeros(D)
            for c in range(n_classes)
        ])

        # Pooled within-class covariance
        center_vecs = torch.cat([
            embs[labels == c] - mus[c].unsqueeze(0)
            for c in range(n_classes)
            if (labels == c).sum() > 0
        ])

        # When every support sample is its own class mean (K=1 per class),
        # all center_vecs are zero → covariance is the zero matrix → solving
        # gives W ∝ D×1e4×mus, i.e. logits in the millions → softmax becomes
        # one-hot and class probs for absent/rare classes are non-zero, breaking
        # row-sum assumptions in roc_auc_score. Fall back to prototype model.
        if center_vecs.abs().max().item() < 1e-8:
            ps = torch.ones(n_classes) / n_classes
            W = mus.t()                                 # (D, C) — prototype model
            b = ps.log() - (mus @ W).diag() / 2
            return W, b

        cov = center_vecs.T.cov()
        # Regularised covariance: absolute epsilon floor guarantees positive
        # definiteness even when trace≈0 (e.g. K=1 with near-identical embeddings).
        eps = max(cov.trace().item(), 1e-4)
        reg_cov = (center_vecs.shape[0] - 1) * cov + eps * torch.eye(D)
        W = D * torch.linalg.solve(reg_cov, mus.t())   # (D, C)

        ps = torch.ones(n_classes) / n_classes
        b = ps.log() - (mus @ W).diag() / 2            # (C,)
        return W, b

    def _search_alpha(
        self,
        support_embs: torch.Tensor,
        clip_logits: torch.Tensor,
        W: torch.Tensor,
        b: torch.Tensor,
        support_labels: List[int],
        n_classes: int,
        scoring: str = "softmax",
        target_class: int = 1,
    ) -> float:
        y_true = np.array(support_labels)
        binary_labels = (y_true == target_class).astype(np.int32)
        if binary_labels.sum() == 0 or binary_labels.sum() == len(binary_labels):
            return 1.0

        gda_raw = support_embs.float() @ W + b
        auc_map: dict = {}
        best_auc = 0.0

        for alpha in self.alpha_list:
            logits = clip_logits + alpha * gda_raw
            scores = _auc_scores(logits, scoring)
            try:
                if n_classes == 2:
                    auc = float(roc_auc_score(binary_labels, scores[:, target_class]))
                else:
                    auc = float(roc_auc_score(y_true, scores, multi_class="ovr", average="macro"))
                auc_map[alpha] = auc
                if auc > best_auc:
                    best_auc = auc
            except ValueError:
                pass

        if not auc_map:
            return 1.0

        # Fix 2: prefer the smallest alpha within AUC_MARGIN of the best.
        # Prevents a marginally better large alpha from dominating (e.g. TIMO K=256
        # picks alpha=1 over alpha=0.1 for a 0.001 AUC gain → 150x clip → saturation).
        AUC_MARGIN = 0.005
        best_alpha = max(auc_map, key=lambda a: auc_map[a])  # fallback
        for alpha in sorted(auc_map):
            if auc_map[alpha] >= best_auc - AUC_MARGIN:
                best_alpha = alpha
                break

        # Fix 1: when support is perfectly classified (AUC=1.0 plateau), the smallest
        # alpha is chosen — but it may be too weak to generalise when clip is inverted
        # (K=32/K=16 pattern: alpha=0.01 gives only 4.7x clip contribution on query).
        # Use smoothed log-loss (ε=0.1) to select a calibrated alpha from the plateau;
        # it penalises both under-confident (alpha too small) and over-confident
        # (alpha too large) predictions, converging on P≈0.9 for support samples.
        if n_classes == 2 and best_auc >= 1.0 - 1e-6:
            eps = 0.1
            best_loss, best_alpha_ls = float("inf"), best_alpha
            for alpha in sorted(auc_map):
                logits = (clip_logits + alpha * gda_raw).float()
                p = torch.softmax(logits, dim=-1).numpy()[:, target_class]
                y_s = np.where(binary_labels == 1, 1.0 - eps, eps)
                loss = -float(np.mean(
                    y_s * np.log(p + 1e-7) + (1.0 - y_s) * np.log(1.0 - p + 1e-7)
                ))
                if loss < best_loss:
                    best_loss, best_alpha_ls = loss, alpha
            best_alpha = best_alpha_ls

        return best_alpha
