"""TIMO — training-free adaptation via text/instance matching order.

Ranks and reweights the class probe embeddings by how well each one matches the
K support embeddings, then fits GDA over the reweighted set. The idea it borrows
from the vision setting: agreement between the two matching orders (text->instance
and instance->text) is itself a usable signal, and it costs no gradient steps.

After Zhang et al., "Training-Free Few-Shot Adaptation via Text-Image Mutual
Matching Order" (TIMO), applied here to tabular embeddings.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .base import FewShotMethod, AdaptedPredictor, _auc_scores
from .gda import GDAMethod


class _TIMOPredictor(AdaptedPredictor):
    def __init__(self, W: torch.Tensor, b: torch.Tensor, alpha: float):
        self.W = W
        self.b = b
        self.alpha = alpha

    def predict(self, query_embs: torch.Tensor, clip_logits: torch.Tensor) -> torch.Tensor:
        timo_logits = query_embs.float() @ self.W + self.b
        return clip_logits + self.alpha * timo_logits


class TIMOMethod(FewShotMethod):
    """
    TIMO: ranks probe texts by similarity to support images,
    builds a combined feature set, then fits GDA.

    n_quick_search : number of β candidates to try for text selection.
    """

    name = "timo"

    def __init__(
        self,
        n_quick_search: int = 10,
        alpha_list: Optional[List[float]] = None,
        scoring: str = "softmax",
    ):
        self.n_quick_search = n_quick_search
        self.alpha_list = alpha_list or [10 ** i for i in range(-4, 5)]
        self.scoring = scoring
        self._gda = GDAMethod(alpha_list=self.alpha_list, scoring=scoring)

    def adapt(
        self,
        support_embs: torch.Tensor,
        support_labels: List[int],
        probe_embs: torch.Tensor,
        n_classes: int,
        target_class: int = 1,
    ) -> _TIMOPredictor:
        labels_v = torch.tensor(support_labels, dtype=torch.long)
        clip_logits = support_embs @ probe_embs.t()  # (n_support, C)

        # Sort probe texts by matching score with support per class
        vecs_t, weights_t = self._vec_sort(probe_embs, support_embs, labels_v, n_classes)

        # Search β (proportion of top texts to use).
        # Deduplicate: many β values may map to the same n_keep (especially
        # when there is only 1 probe text per class), so skip identical fits.
        beta_candidates = np.linspace(0.1, 1.0, self.n_quick_search)
        n_probe = vecs_t.shape[1]
        seen_n_keeps: set = set()
        unique_beta_candidates = []
        for beta in beta_candidates:
            nk = max(1, int(beta * n_probe))
            if nk not in seen_n_keeps:
                seen_n_keeps.add(nk)
                unique_beta_candidates.append(beta)

        best_auc, best_beta = 0.0, 1.0
        y_true = np.array(support_labels)
        binary_labels = (y_true == target_class).astype(np.int32)

        if binary_labels.sum() > 0 and binary_labels.sum() < len(binary_labels):
            for beta in unique_beta_candidates:
                n_keep = max(1, int(beta * n_probe))
                # Weighted text embedding for each class
                top_vecs = vecs_t[:, :n_keep, :]      # (C, n_keep, D)
                top_w = weights_t[:, :n_keep]          # (C, n_keep)
                top_w = top_w / (top_w.sum(dim=1, keepdim=True) + 1e-8)
                # Weighted mean per class → (C, D)
                timo_embs = (top_vecs * top_w.unsqueeze(-1)).sum(dim=1)
                timo_embs = timo_embs / (timo_embs.norm(dim=-1, keepdim=True) + 1e-8)

                # Fit GDA on combined (user + timo text) features
                combined = torch.cat([support_embs, timo_embs], dim=0)
                combined_labels = list(support_labels) + list(range(n_classes))

                try:
                    W, b = self._gda._fit(combined, combined_labels, n_classes)
                    gda_raw = support_embs.float() @ W + b
                    logits = clip_logits + gda_raw
                    scores = _auc_scores(logits, self.scoring)
                    if n_classes == 2:
                        auc = roc_auc_score(binary_labels, scores[:, target_class])
                    else:
                        auc = roc_auc_score(y_true, scores, multi_class="ovr", average="macro")
                    if auc > best_auc:
                        best_auc, best_beta = auc, beta
                except (ValueError, torch.linalg.LinAlgError):
                    continue

        # Final fit with best β
        n_keep = max(1, int(best_beta * vecs_t.shape[1]))
        top_vecs = vecs_t[:, :n_keep, :]
        top_w = weights_t[:, :n_keep]
        top_w = top_w / (top_w.sum(dim=1, keepdim=True) + 1e-8)
        timo_embs = (top_vecs * top_w.unsqueeze(-1)).sum(dim=1)
        timo_embs = timo_embs / (timo_embs.norm(dim=-1, keepdim=True) + 1e-8)

        combined = torch.cat([support_embs, timo_embs], dim=0)
        combined_labels = list(support_labels) + list(range(n_classes))
        W, b = self._gda._fit(combined, combined_labels, n_classes)
        alpha = self._gda._search_alpha(
            support_embs, clip_logits, W, b, support_labels, n_classes, self.scoring,
            target_class=target_class,
        )
        return _TIMOPredictor(W, b, alpha)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _vec_sort(
        probe_embs: torch.Tensor,
        support_embs: torch.Tensor,
        support_labels: torch.Tensor,
        n_classes: int,
    ):
        """
        Sort probe embeddings by matching score with support per class.

        Returns
        -------
        vecs_t   : (C, 1, D)
        weights_t: (C, 1)
        """
        weights = []
        for c in range(n_classes):
            mask = support_labels == c
            if mask.sum() == 0:
                weights.append(torch.tensor(0.0))
                continue
            class_support = support_embs[mask]
            sims = class_support @ probe_embs[c]
            weights.append(sims.mean())

        weights_t = torch.stack(weights).unsqueeze(1)   # (C, 1)
        vecs_t = probe_embs.unsqueeze(1)                # (C, 1, D)
        return vecs_t, weights_t
