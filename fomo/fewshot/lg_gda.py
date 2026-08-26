"""Language-Guided GDA — the probe as a prior on the class mean.

    class_mean = beta * probe_embedding + (1 - beta) * empirical_mean

with beta chosen on the support set. Standard GDA estimates the class mean from
K examples alone, which at K=1 means a single point *is* the estimate; anchoring
it to the probe embedding keeps that estimate from collapsing.

Not reported in the paper's LendingClub tables — kept here because it is part of
the method family and is cheap to run.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from .base import FewShotMethod, AdaptedPredictor, _torch_auc


class _LGGDAPredictor(AdaptedPredictor):
    def __init__(self, W: torch.Tensor, b: torch.Tensor, alpha: float):
        self.W = W
        self.b = b
        self.alpha = alpha

    def predict(self, query_embs: torch.Tensor, clip_logits: torch.Tensor) -> torch.Tensor:
        gda_logits = query_embs.float() @ self.W + self.b
        return clip_logits + self.alpha * gda_logits


class LGGDAMethod(FewShotMethod):
    """
    Language-Guided GDA.

    Class means are blended: μ_c = β · probe_c + (1-β) · empirical_mean_c
    β and the CLIP-mixing coefficient α are both searched on the support set.
    """

    name = "lg_gda"

    DEFAULT_BETA_LIST = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    DEFAULT_ALPHA_LIST = [10 ** i for i in range(-4, 5)]

    def __init__(
        self,
        beta_list: Optional[List[float]] = None,
        alpha_list: Optional[List[float]] = None,
        scoring: str = "softmax",
    ):
        self.beta_list = beta_list or self.DEFAULT_BETA_LIST
        self.alpha_list = alpha_list or self.DEFAULT_ALPHA_LIST
        self.scoring = scoring

    def adapt(
        self,
        support_embs: torch.Tensor,
        support_labels: List[int],
        probe_embs: torch.Tensor,
        n_classes: int,
        target_class: int = 1,
    ) -> _LGGDAPredictor:
        labels_t = torch.tensor(support_labels, dtype=torch.long)
        clip_logits = support_embs.float() @ probe_embs.float().t()

        best_auc = -1.0
        best_params = (0.5, 1.0)

        for beta in self.beta_list:
            W, b = self._fit(support_embs, labels_t, probe_embs, n_classes, beta)
            gda_raw = support_embs.float() @ W + b
            for alpha in self.alpha_list:
                logits = clip_logits + alpha * gda_raw
                auc = _torch_auc(logits, labels_t, n_classes, target_class, self.scoring)
                if auc > best_auc:
                    best_auc = auc
                    best_params = (beta, alpha)

        best_beta, best_alpha = best_params
        W, b = self._fit(support_embs, labels_t, probe_embs, n_classes, best_beta)
        return _LGGDAPredictor(W, b, best_alpha)

    def _fit(
        self,
        support_embs: torch.Tensor,
        labels: torch.Tensor,
        probe_embs: torch.Tensor,
        n_classes: int,
        beta: float,
    ):
        embs = support_embs.float()
        D = embs.shape[1]

        empirical_means = torch.stack([
            embs[labels == c].mean(dim=0) if (labels == c).sum() > 0 else torch.zeros(D)
            for c in range(n_classes)
        ])  # (C, D)

        # Language-guided means: β · probe + (1-β) · empirical
        mus = beta * probe_embs.float() + (1.0 - beta) * empirical_means  # (C, D)

        center_vecs = torch.cat([
            embs[labels == c] - mus[c].unsqueeze(0)
            for c in range(n_classes)
            if (labels == c).sum() > 0
        ])

        if center_vecs.shape[0] < 2:
            # Degenerate case — return identity-like weights
            W = mus.t()           # (D, C)
            b = torch.zeros(n_classes)
            return W, b

        cov = center_vecs.T.cov()
        eps = max(cov.trace().item(), 1e-4)
        reg_cov = (center_vecs.shape[0] - 1) * cov + eps * torch.eye(D)
        W = D * torch.linalg.solve(reg_cov, mus.t())   # (D, C)
        ps = torch.ones(n_classes) / n_classes
        b = ps.log() - (mus @ W).diag() / 2
        return W, b
