"""Interface shared by every few-shot adaptation head.

A head sees three things and never touches the encoder:

  support_embs   (K*C, D) embeddings of the labelled examples
  probe_embs     (C, D)   the class probes, already encoded
  clip_logits    (N, C)   the zero-shot similarity logits for the queries

and returns adapted ``(N, C)`` logits. Because the encoder stays frozen, adding
a task means encoding one sentence and running one of these — not retraining.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import torch


def _auc_scores(logits: torch.Tensor, scoring: str) -> "np.ndarray":
    """Convert logits to scores for use with roc_auc_score.

    Parameters
    ----------
    logits : (N, C)
    scoring : 'softmax' | 'raw'
        'softmax' → class probabilities (float64 for numerical precision).
        'raw'     → logits as-is (float32).
    """
    import numpy as np  # local to avoid top-level dep in base
    if scoring == "softmax":
        return torch.softmax(logits.double(), dim=-1).detach().numpy()
    elif scoring == "raw":
        return logits.float().detach().numpy()
    else:
        raise ValueError(f"scoring must be 'softmax' or 'raw', got {scoring!r}")


def _binary_auc(scores: torch.Tensor, pos_mask: torch.Tensor) -> float:
    """Binary ROC AUC via the Wilcoxon rank-sum formula — GPU-compatible.

    AUC = (R_pos - n_pos*(n_pos+1)/2) / (n_pos * n_neg)

    where R_pos is the sum of 1-based ranks of positive samples when all
    samples are sorted by score in ascending order.  Equivalent to the
    standard trapezoidal ROC AUC; handles ties by stable sort (consistent
    with sklearn's average='micro' tie-breaking).

    Returns float('nan') when only one class is present.
    """
    n_pos = int(pos_mask.sum().item())
    n_neg = len(pos_mask) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    sorted_idx   = torch.argsort(scores)                         # ascending
    sorted_pos   = pos_mask[sorted_idx].float()                  # 1 = positive at that rank
    ranks        = torch.arange(1, len(scores) + 1,
                                dtype=torch.float32, device=scores.device)
    pos_rank_sum = (sorted_pos * ranks).sum()
    return ((pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


def _torch_auc(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
    target_class: int,
    scoring: str,
) -> float:
    """Pure-PyTorch ROC AUC for use inside few-shot grid searches.

    GPU-compatible: all ops stay on the device of `logits`.
    Returns float('nan') when AUC is undefined (single-class input).

    Binary:     AUC for `target_class` vs rest.
    Multiclass: macro-average of one-vs-rest AUC over all classes.
    """
    if scoring == "softmax":
        scores = torch.softmax(logits.float(), dim=-1)   # (N, C)
    else:
        scores = logits.float()

    labels = labels.to(scores.device)

    if n_classes == 2:
        return _binary_auc(scores[:, target_class], labels == target_class)

    aucs = [_binary_auc(scores[:, c], labels == c) for c in range(n_classes)]
    valid = [a for a in aucs if a == a]   # discard NaN (single-class slice)
    return sum(valid) / len(valid) if valid else float("nan")


class FewShotMethod(ABC):
    """
    Abstract interface for few-shot adaptation methods.

    Subclasses implement `adapt()` which takes support embeddings and
    returns a callable (or the adapted logits directly) for the query set.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier, e.g. 'gda'."""

    @abstractmethod
    def adapt(
        self,
        support_embs: torch.Tensor,
        support_labels: List[int],
        probe_embs: torch.Tensor,
        n_classes: int,
        target_class: int = 1,
    ) -> "AdaptedPredictor":
        """
        Fit the few-shot adapter on the support set.

        Parameters
        ----------
        support_embs : (n_support, D)
            L2-normalised user embeddings for the support set.
        support_labels : list of int, length n_support
            Class label per support sample.
        probe_embs : (C, D)
            L2-normalised text embeddings for each class.
        n_classes : int
            Number of classes C.
        target_class : int
            Index of the positive/target class used for binary AUC during
            hyperparameter search.  Default 1 (binary standard); set to 0
            for probes where the target is the first class (e.g. gender/female).

        Returns
        -------
        AdaptedPredictor
            An object with a `predict(query_embs, clip_logits)` method.
        """


class AdaptedPredictor(ABC):
    """
    Returned by FewShotMethod.adapt().  Applies to any query set.
    """

    @abstractmethod
    def predict(
        self,
        query_embs: torch.Tensor,
        clip_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        query_embs : (N, D)
            L2-normalised query user embeddings.
        clip_logits : (N, C)
            Baseline logits from CLIP (probe_embs @ query_embs.T scaled).

        Returns
        -------
        logits : (N, C)
            Final logits combining CLIP baseline and adaptation signal.
        """
