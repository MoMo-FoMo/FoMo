"""Tip-Adapter — a non-parametric cache over the support set.

Support embeddings are the keys, their one-hot labels the values. A query is
scored by affinity to the cache, ``exp(-beta * (1 - sim)) @ values``, and that
score is added to the zero-shot probe logits. Nothing is trained: beta (affinity
sharpness) and alpha (mixing weight) are searched on the support set itself.

After Zhang et al., "Tip-Adapter: Training-free Adaption of CLIP for Few-shot
Classification" (ECCV 2022), applied here to tabular embeddings.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .base import FewShotMethod, AdaptedPredictor, _auc_scores


class _TipPredictor(AdaptedPredictor):
    def __init__(self, cache_keys: torch.Tensor, cache_values: torch.Tensor,
                 beta: float, alpha: float):
        self.cache_keys = cache_keys    # (n_support, D)
        self.cache_values = cache_values  # (n_support, C)
        self.beta = beta
        self.alpha = alpha

    def predict(self, query_embs: torch.Tensor, clip_logits: torch.Tensor) -> torch.Tensor:
        affinity = query_embs @ self.cache_keys.t()  # (N, n_support)
        cache_logits = ((-1) * (self.beta - self.beta * affinity)).exp() @ self.cache_values
        return clip_logits + self.alpha * cache_logits


class TipAdapterMethod(FewShotMethod):
    """
    Tip-Adapter few-shot method with β and α grid search.
    """

    name = "tip_adapter"

    def __init__(
        self,
        search_beta: List[float] | None = None,
        search_alpha: List[float] | None = None,
        scoring: str = "softmax",
    ):
        self.search_beta  = search_beta  or [i * 5.0 / 20 + 0.1 for i in range(20)]
        self.search_alpha = search_alpha or [i * 5.0 / 20 + 0.1 for i in range(20)]
        self.scoring = scoring

    def adapt(
        self,
        support_embs: torch.Tensor,
        support_labels: List[int],
        probe_embs: torch.Tensor,
        n_classes: int,
        target_class: int = 1,
    ) -> _TipPredictor:
        # Build cache
        cache_keys = support_embs  # (n_support, D)
        cache_values = torch.zeros(len(support_labels), n_classes)
        for i, l in enumerate(support_labels):
            cache_values[i, l] = 1.0

        # CLIP baseline logits on support set
        clip_logits = support_embs @ probe_embs.t()  # (n_support, C)

        # Grid search β and α to maximise AUC on the support set itself
        y_true = np.array(support_labels)
        binary_labels = (y_true == target_class).astype(np.int32)
        best_auc, best_beta, best_alpha = 0.0, 1.0, 1.0

        if binary_labels.sum() > 0 and binary_labels.sum() < len(binary_labels):
            # Depends on neither beta nor alpha, so compute it once rather than
            # 400 times inside the grid.
            affinity = support_embs @ cache_keys.t()
            for beta in self.search_beta:
                # exp() depends on beta but not alpha — hoist it out of the inner loop too.
                cache_l = ((-1) * (beta - beta * affinity)).exp() @ cache_values
                for alpha in self.search_alpha:
                    logits = clip_logits + alpha * cache_l
                    scores = _auc_scores(logits, self.scoring)
                    try:
                        if n_classes == 2:
                            auc = roc_auc_score(binary_labels, scores[:, target_class])
                        else:
                            auc = roc_auc_score(y_true, scores, multi_class="ovr", average="macro")
                        if auc > best_auc:
                            best_auc, best_beta, best_alpha = auc, beta, alpha
                    except ValueError:
                        continue

        return _TipPredictor(cache_keys, cache_values, best_beta, best_alpha)
