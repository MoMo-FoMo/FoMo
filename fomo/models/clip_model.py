"""The FoMo encoder pair: a tabular encoder and a text encoder in one space.

Tabular branch (``UserEncoder`` / ``UserEncoderV2``)
    v1  Linear(D->hidden) -> GELU -> Linear(hidden->768), ~230K params.
    v2  input_proj -> n_blocks x pre-norm residual block -> output_proj.
        The published LendingClub model is v2 with hidden=256 and 6 blocks.

Text branch
    A SentenceTransformer (``all-mpnet-base-v2``) with all but the last N
    transformer layers frozen, followed by a linear projection. Unfreezing a
    couple of layers lets the text side move toward the tabular distribution;
    unfreezing all of it destroys the pretrained sentence geometry that makes
    unseen probes work at inference.

Both branches L2-normalise into a shared 768-dim space with a learnable
temperature, and are trained with a symmetric InfoNCE loss. **No labels are
used at any point in training.**

The ``user_*`` naming is historical — a "user" here is a table row. The names
are load-bearing: they appear as keys in the released checkpoints.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer


class UserEncoder(nn.Module):
    """V1: shallow two-layer MLP.  Linear(D→hidden_dim) → GELU → Linear(hidden_dim→embed_dim)."""

    def __init__(self, input_dim: int = 128, embed_dim: int = 768, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ResidualBlock(nn.Module):
    """Pre-norm feedforward residual block: LayerNorm → Linear → GELU → Dropout → Linear → Dropout + skip."""

    def __init__(self, dim: int, expansion: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expansion, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm(x))


class UserEncoderV2(nn.Module):
    """V2: deep residual MLP encoder — substantially stronger than V1.

    Stages
    ------
    input_proj  : Linear(input_dim → hidden_dim) → LayerNorm → GELU
    blocks      : n_blocks × ResidualBlock(hidden_dim, expansion=2)
    output_proj : Linear(hidden_dim → embed_dim)

    The published LendingClub encoder uses input_dim=75, hidden_dim=256,
    n_blocks=6, dropout=0.1 — 1.80 M parameters in this branch.
    """

    def __init__(
        self,
        input_dim: int = 128,
        embed_dim: int = 768,
        hidden_dim: int = 512,
        n_blocks: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [_ResidualBlock(hidden_dim, expansion=2, dropout=dropout) for _ in range(n_blocks)]
        )
        self.output_proj = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.output_proj(x)


class MyCLIP(nn.Module):
    def __init__(self, user_encoder: nn.Module, text_encoder: nn.Module, embed_dim: int = 768):
        super().__init__()
        self.user_encoder = user_encoder
        self.text_encoder = text_encoder
        self.text_proj = nn.Linear(embed_dim, embed_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def encode_texts(self, texts: list) -> torch.Tensor:
        device = next(self.parameters()).device
        features = self.text_encoder.tokenize(texts)
        features = {k: v.to(device) for k, v in features.items()}
        with torch.set_grad_enabled(self.training):
            emb = self.text_encoder(features)["sentence_embedding"]
        emb = self.text_proj(emb)
        return F.normalize(emb, dim=-1)

    def encode_users(self, user_emb: torch.Tensor) -> torch.Tensor:
        emb = self.user_encoder(user_emb)
        return F.normalize(emb, dim=-1)

    def forward(self, user_emb: torch.Tensor, texts: list):
        user_features = self.encode_users(user_emb)
        text_features = self.encode_texts(texts)
        scale = self.logit_scale.exp()
        logits_per_user = scale * user_features @ text_features.t()
        return logits_per_user, logits_per_user.t()


def clip_infonce_loss(logits_per_user: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE: diagonal = positive pairs."""
    N = logits_per_user.shape[0]
    labels = torch.arange(N, device=logits_per_user.device)
    loss_u = F.cross_entropy(logits_per_user, labels)
    loss_t = F.cross_entropy(logits_per_user.t(), labels)
    return (loss_u + loss_t) / 2


_ST_CACHE: dict[str, SentenceTransformer] = {}


def _get_text_encoder(name: str) -> SentenceTransformer:
    """Load SentenceTransformer once and reuse — avoids reloading 199 tensors per dataset."""
    if name not in _ST_CACHE:
        print(f"  [ST] Loading SentenceTransformer '{name}' ...")
        _ST_CACHE[name] = SentenceTransformer(name)
    return _ST_CACHE[name]


def make_clip(
    input_dim: int = 128,
    text_encoder_name: str = "all-mpnet-base-v2",
    n_unfreeze_text_layers: int = 2,
    encoder_type: str = "v1",
    hidden_dim: int = 256,
    n_blocks: int = 2,
    dropout: float = 0.1,
) -> MyCLIP:
    """Build MyCLIP with a configurable UserEncoder.

    encoder_type
    ------------
    "v1"  → UserEncoder   (Linear → GELU → Linear, ~230 K params, default hidden_dim=256)
    "v2"  → UserEncoderV2 (input_proj → n residual blocks → output_proj, ~4–6 M params,
                           default hidden_dim=512, n_blocks=4)

    n_unfreeze_text_layers
    ----------------------
    0  → text encoder fully frozen (recommended default)
    N  → unfreeze the last N transformer layers + pooler at lr/5
    """
    text_encoder = _get_text_encoder(text_encoder_name)
    for p in text_encoder.parameters():
        p.requires_grad = False
    if n_unfreeze_text_layers > 0:
        transformer_module = text_encoder[0]
        encoder_layers = transformer_module.auto_model.encoder.layer
        n_layers = len(encoder_layers)
        for layer in encoder_layers[n_layers - n_unfreeze_text_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        pooler = getattr(transformer_module.auto_model, "pooler", None)
        if pooler is not None:
            for p in pooler.parameters():
                p.requires_grad = True

    embed_dim = text_encoder.get_sentence_embedding_dimension()

    if encoder_type == "v1":
        user_encoder = UserEncoder(input_dim, embed_dim, hidden_dim)
    elif encoder_type == "v2":
        user_encoder = UserEncoderV2(input_dim, embed_dim, hidden_dim, n_blocks, dropout)
    else:
        raise ValueError(f"encoder_type must be 'v1' or 'v2', got {encoder_type!r}")

    return MyCLIP(user_encoder, text_encoder, embed_dim)


@torch.no_grad()
def get_user_embeddings(
    model: MyCLIP,
    ae_embeddings: torch.Tensor,
    batch_size: int = 512,
    device: str = "cpu",
) -> torch.Tensor:
    model = model.to(device).eval()
    parts = []
    loader = DataLoader(TensorDataset(ae_embeddings), batch_size=batch_size)
    for (x,) in loader:
        parts.append(model.encode_users(x.to(device)).cpu())
    return torch.cat(parts)
