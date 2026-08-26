"""Few-shot adaptation heads that operate on frozen FoMo embeddings.

None of these touch the encoder: they see the K support embeddings, the probe
embeddings, and the zero-shot logits, and return adapted logits. That is what
makes a task switch cost milliseconds rather than a retraining run.
"""

from .base import FewShotMethod, AdaptedPredictor
from .prototype import PrototypeMethod
from .tip_adapter import TipAdapterMethod
from .gda import GDAMethod
from .timo import TIMOMethod
from .lg_gda import LGGDAMethod
from .pairwise import (
    FomoPairwiseClassifier, TextGuidedPairwiseRanker, SupervisedPairwiseRanker,
)

REGISTRY: dict[str, type] = {
    "prototype": PrototypeMethod,
    "tip_adapter": TipAdapterMethod,
    "gda": GDAMethod,
    "timo": TIMOMethod,
    "lg_gda": LGGDAMethod,
}


def get_method(name: str) -> FewShotMethod:
    if name not in REGISTRY:
        raise ValueError(f"unknown few-shot method {name!r}; choose from {list(REGISTRY)}")
    return REGISTRY[name]()


__all__ = [
    "FewShotMethod", "AdaptedPredictor", "PrototypeMethod", "TipAdapterMethod",
    "GDAMethod", "TIMOMethod", "LGGDAMethod", "FomoPairwiseClassifier",
    "TextGuidedPairwiseRanker", "SupervisedPairwiseRanker", "get_method", "REGISTRY",
]
