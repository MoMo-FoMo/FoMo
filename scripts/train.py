#!/usr/bin/env python
"""Train the FoMo encoder pair on LendingClub.

    python scripts/train.py --descriptions qwen3-8b --device cuda

Roughly 1.5-2.5 hours on one A100/H100 at the default 200 epochs with early
stopping. Writes encoder weights, the test-split embeddings, the loss history
and a loss curve into checkpoints/lendingclub/<descriptions>/<tag>/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fomo import config as C
from fomo.dataset import load_dataset
from fomo.evaluate import set_seed
from fomo.models.clip_model import get_user_embeddings
from fomo.train import build_model, save_run, train_contrastive


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptions", default="template",
                    choices=["template", "qwen3-8b", "gpt-4o"],
                    help="which training-description set to align against")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=C.CLIP_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--force", action="store_true", help="retrain over an existing run")
    args = ap.parse_args()

    set_seed(C.SEED_BASE)
    out_dir = C.run_dir(args.descriptions)
    if (out_dir / "encoder.pt").exists() and not args.force:
        print(f"Already trained: {out_dir}\nPass --force to retrain.")
        return

    print(f"Device       : {args.device}")
    print(f"Descriptions : {args.descriptions}")
    print(f"Output       : {out_dir}")

    data = load_dataset(descriptions=args.descriptions)
    train_idx, test_idx = data["train_idx"], data["test_idx"]
    feats_train = data["features"][train_idx]
    feats_test = data["features"][test_idx]
    descs_train = [data["descriptions"][i] for i in train_idx]

    print(f"\nEncoder: {C.ENCODER_TYPE} hidden={C.HIDDEN_DIM} blocks={C.N_BLOCKS} "
          f"dropout={C.DROPOUT} unfreeze_text={C.N_UNFREEZE_TEXT_LAYERS}")
    model = build_model(input_dim=feats_train.shape[1])

    model, history = train_contrastive(
        model, feats_train, descs_train,
        epochs=args.epochs, batch_size=args.batch_size, device=args.device)

    embs_test = get_user_embeddings(model, feats_test, device=args.device)
    save_run(out_dir, model, history, feats_train.shape[1], embs_test)
    print(f"\nSaved -> {out_dir}")
    print(f"Test embeddings: {tuple(embs_test.shape)}")
    print("\nNext: python scripts/evaluate.py --descriptions "
          f"{args.descriptions}")


if __name__ == "__main__":
    main()
