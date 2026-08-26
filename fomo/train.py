"""Contrastive training of the FoMo encoder pair.

Section III-C. One symmetric InfoNCE objective over (feature vector, description)
pairs; no labels enter anywhere. The tabular branch sees the full-precision
75-dim feature vector, while the text branch sees the quantile-binned
description — the discretisation is the alignment *target*, not a loss of
information on the tabular side.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .models.clip_model import clip_infonce_loss, get_user_embeddings, make_clip


def build_model(input_dim: int, n_unfreeze_text_layers: Optional[int] = None):
    """Instantiate the encoder pair at the published configuration."""
    return make_clip(
        input_dim=input_dim,
        text_encoder_name=C.TEXT_ENCODER,
        n_unfreeze_text_layers=(
            C.N_UNFREEZE_TEXT_LAYERS if n_unfreeze_text_layers is None
            else n_unfreeze_text_layers
        ),
        encoder_type=C.ENCODER_TYPE,
        hidden_dim=C.HIDDEN_DIM,
        n_blocks=C.N_BLOCKS,
        dropout=C.DROPOUT,
    )


def train_contrastive(
    model,
    features: torch.Tensor,
    descriptions: List[str],
    epochs: int = C.CLIP_EPOCHS,
    batch_size: int = C.BATCH_SIZE,
    lr: float = C.LEARNING_RATE,
    device: str = "cpu",
    val_frac: float = C.VAL_SPLIT,
    patience: int = C.PATIENCE,
    verbose: bool = True,
):
    """Symmetric InfoNCE with a held-out validation split and early stopping.

    The validation split is carved out with a fixed generator seed so that a
    re-run selects the same held-out rows. Returns ``(model_on_cpu, history)``;
    the returned model is the *best-validation* checkpoint, not the last epoch.
    """
    N = len(features)
    if val_frac > 0.0:
        n_val = max(1, int(N * val_frac))
        perm = torch.randperm(N, generator=torch.Generator().manual_seed(0))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        feats_tr = features[train_idx]
        desc_tr = [descriptions[i] for i in train_idx.tolist()]
        feats_val = features[val_idx]
        desc_val = [descriptions[i] for i in val_idx.tolist()]
        print(f"  split: {len(feats_tr)} train / {len(feats_val)} val (val_frac={val_frac:.2f})")
    else:
        feats_tr, desc_tr = features, descriptions
        feats_val = desc_val = None

    model = model.to(device)

    # The unfrozen text layers train at lr/5: they arrive pretrained and a full
    # learning rate pulls them off the manifold the sentence encoder starts on.
    text_param_ids = {id(p) for p in model.text_encoder.parameters() if p.requires_grad}
    text_params = [p for p in model.parameters() if p.requires_grad and id(p) in text_param_ids]
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in text_param_ids]
    opt = torch.optim.AdamW(
        [{"params": other_params, "lr": lr}, {"params": text_params, "lr": lr / 5}],
        weight_decay=C.WEIGHT_DECAY,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    text_trainable = sum(p.numel() for p in model.text_encoder.parameters() if p.requires_grad)
    print(f"  trainable params: {total_params:,} "
          f"(text {text_trainable:,} @ lr={lr / 5:.2e}, other {total_params - text_trainable:,} @ lr={lr:.2e})")

    N_tr = len(feats_tr)
    t_start = time.perf_counter()
    best_val, best_state, no_improve = float("inf"), None, 0
    train_history: list[float] = []
    val_history: list[float] = []

    model.train()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(N_tr)
        total_loss, n_batches = 0.0, 0
        for s in range(0, N_tr, batch_size):
            bi = perm[s:s + batch_size]
            opt.zero_grad()
            logits, _ = model(feats_tr[bi].to(device), [desc_tr[i] for i in bi.tolist()])
            loss = clip_infonce_loss(logits)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        sched.step()
        epoch_loss = total_loss / n_batches
        train_history.append(epoch_loss)

        # Log every epoch on short runs, every 10th on long ones — otherwise a
        # smoke run with --epochs 3 prints nothing at all while it works.
        log_every = 1 if epochs <= 20 else 10
        if feats_val is None:
            if verbose and epoch % log_every == 0:
                print(f"  epoch {epoch:3d}/{epochs}  loss={epoch_loss:.4f}  "
                      f"({time.perf_counter() - t_start:.0f}s elapsed)", flush=True)
            continue

        model.eval()
        total_val, nv = 0.0, 0
        with torch.no_grad():
            perm_v = torch.randperm(len(feats_val))
            for s in range(0, len(feats_val), batch_size):
                bi_v = perm_v[s:s + batch_size]
                lv, _ = model(feats_val[bi_v].to(device), [desc_val[i] for i in bi_v.tolist()])
                total_val += clip_infonce_loss(lv).item()
                nv += 1
        val_loss = total_val / max(nv, 1)
        val_history.append(val_loss)
        model.train()

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and epoch % log_every == 0:
            el = time.perf_counter() - t_start
            eta = el / epoch * (epochs - epoch)
            print(f"  epoch {epoch:3d}/{epochs}  train={epoch_loss:.4f}  val={val_loss:.4f}  "
                  f"best_val={best_val:.4f}  no_improve={no_improve}/{patience or 'inf'}  "
                  f"[{el/60:.1f}m elapsed, ~{eta/60:.0f}m left]", flush=True)
        if patience > 0 and no_improve >= patience:
            if verbose:
                print(f"  early stop at epoch {epoch} (best_val={best_val:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu().eval(), {"train": train_history, "val": val_history}


def save_run(out_dir: Path, model, history: dict, input_dim: int,
             test_embeddings: torch.Tensor) -> None:
    """Persist weights, config, embeddings and the loss curve for one run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "encoder.pt")
    torch.save(test_embeddings, out_dir / "test_embeddings.pt")
    torch.save(history, out_dir / "loss_history.pt")
    (out_dir / "config.json").write_text(json.dumps({
        "input_dim": input_dim,
        "encoder_type": C.ENCODER_TYPE,
        "hidden_dim": C.HIDDEN_DIM,
        "n_blocks": C.N_BLOCKS,
        "dropout": C.DROPOUT,
        "n_unfreeze_text_layers": C.N_UNFREEZE_TEXT_LAYERS,
        "text_encoder_name": C.TEXT_ENCODER,
    }, indent=2))
    _plot_loss_curve(history, out_dir)


def load_run(run_dir: Path, device: str = "cpu"):
    """Restore a trained encoder from ``run_dir``, reading its own config.

    The text encoder is loaded fully frozen: this path is inference-only, and
    the fine-tuned weights come from the checkpoint regardless.
    """
    cfg = json.loads((run_dir / "config.json").read_text())
    model = make_clip(
        input_dim=cfg["input_dim"],
        text_encoder_name=cfg.get("text_encoder_name", C.TEXT_ENCODER),
        n_unfreeze_text_layers=0,
        encoder_type=cfg["encoder_type"],
        hidden_dim=cfg["hidden_dim"],
        n_blocks=cfg["n_blocks"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(torch.load(run_dir / "encoder.pt", map_location="cpu"))
    return model.to(device).eval()


def _plot_loss_curve(history: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = history.get("train", [])
    if not train:
        return
    val = history.get("val", [])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(train) + 1), train, marker="o", markersize=3, linewidth=1.5, label="Train")
    if val:
        ax.plot(range(1, len(val) + 1), val, marker="s", markersize=3, linewidth=1.5,
                linestyle="--", label="Val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("InfoNCE loss")
    ax.set_title("FoMo contrastive training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(out_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
