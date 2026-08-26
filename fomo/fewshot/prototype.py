"""Prototypical networks — the simplest adaptation head.

Averages the support embeddings per class and ranks queries by cosine similarity
to those means. Included as a reference point rather than a headline method: it
is what every other head here has to beat.
"""

from __future__ import annotations

from typing import List

import torch

from .base import FewShotMethod, AdaptedPredictor


class _PrototypePredictor(AdaptedPredictor):
    def __init__(self, prototypes: torch.Tensor, temperature: float):
        # prototypes: (C, D) L2-normalised
        self.prototypes = prototypes
        self.temperature = temperature

    def predict(self, query_embs: torch.Tensor, clip_logits: torch.Tensor) -> torch.Tensor:
        # Pure prototype logits (ignores clip_logits — prototypes replace probe texts)
        return (query_embs @ self.prototypes.t()) / self.temperature


class PrototypeMethod(FewShotMethod):
    """
    Metric-learning prototype method.

    For each class, averages support embeddings → prototype.
    Query logits = cosine similarity to L2-normalised prototypes.
    """

    name = "prototype"

    def __init__(self, temperature: float = 1.0, scoring: str = "softmax"):
        self.temperature = temperature
        # scoring is unused (no search loop) — accepted for API consistency

    def adapt(
        self,
        support_embs: torch.Tensor,
        support_labels: List[int],
        probe_embs: torch.Tensor,
        n_classes: int,
        target_class: int = 1,
    ) -> _PrototypePredictor:
        labels_t = torch.tensor(support_labels, dtype=torch.long)
        D = support_embs.shape[1]

        prototypes = torch.stack([
            support_embs[labels_t == c].mean(dim=0)
            if (labels_t == c).sum() > 0
            else torch.zeros(D)
            for c in range(n_classes)
        ])  # (C, D)
        prototypes = prototypes / (prototypes.norm(dim=-1, keepdim=True) + 1e-8)
        return _PrototypePredictor(prototypes, self.temperature)
