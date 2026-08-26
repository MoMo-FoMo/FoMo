#!/usr/bin/env python
"""One encoder, many tasks — ask FoMo a question in English and rank 20,000 borrowers.

    python scripts/demo_zero_shot.py
    python scripts/demo_zero_shot.py --probe "a borrower likely to repay early"

Nothing is trained here and no labels are used. The encoder is loaded once, the
probe text is encoded, and every row in the test split is scored by cosine
similarity. Where a ground-truth label happens to exist for the concept, the AUC
is printed so you can see how well the sentence alone did.

This is the whole argument of the paper in one screen: adding a task costs a
sentence, not a training run.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fomo import config as C
from fomo.dataset import load_dataset
from fomo.probes import PROBES
from fomo.train import load_run

# Probe pairs [negative, positive]. The first three are the paper's tasks and have
# labels; the rest are ad-hoc questions with no label anywhere in the dataset —
# they work because the space is language-aligned, not because anyone trained for them.
DEMO_PROBES = {
    "loan default (labelled)": (PROBES["loan_default"], "loan_default"),
    "high interest rate (labelled)": (PROBES["high_int_rate"], "high_int_rate"),
    "financially stretched": ([
        "A borrower with comfortable finances: low debt-to-income, low revolving "
        "utilization, high income, and long stable employment.",
        "A financially stretched borrower: very high debt-to-income, maxed-out "
        "revolving credit, low income, and short employment tenure.",
    ], None),
    "thin credit file": ([
        "An established borrower with many open accounts, a long credit history, "
        "and a mortgage.",
        "A thin-file borrower with very few open credit accounts, a short credit "
        "history, and no mortgage.",
    ], None),
    "consolidating debt": ([
        "A borrower taking a short-term loan for a home improvement or major purchase.",
        "A borrower taking a long 60-month loan to consolidate existing debt and "
        "refinance credit cards.",
    ], None),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptions", default="qwen3-8b",
                    choices=["template", "qwen3-8b", "gpt-4o"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--probe", default=None,
                    help="score one custom concept instead of the built-in set")
    ap.add_argument("--against", default="a typical borrower with average credit standing",
                    help="the contrasting (negative) probe for --probe")
    args = ap.parse_args()

    run_dir = C.run_dir(args.descriptions)
    if not (run_dir / "encoder.pt").exists():
        raise SystemExit(f"No encoder at {run_dir}. Run scripts/train.py first.")

    print("Loading encoder and cached embeddings ...")
    model = load_run(run_dir, device=args.device)
    embs = torch.load(run_dir / "test_embeddings.pt", map_location="cpu").float()

    data = load_dataset(descriptions=args.descriptions)
    test_idx = data["test_idx"]
    labels = {k: v[test_idx] for k, v in data["labels"].items()}
    df = data["df"].iloc[test_idx].reset_index(drop=True)
    print(f"  {len(embs):,} borrowers, {embs.shape[1]}-dim embeddings — "
          "computed once, reused for every question below.\n")

    probes = ({args.probe: ([args.against, args.probe], None)} if args.probe
              else DEMO_PROBES)

    from sklearn.metrics import roc_auc_score

    print(f"{'Concept':<32}{'time':>9}{'AUC':>9}   top-ranked borrower")
    print("-" * 100)
    for name, (texts, label_key) in probes.items():
        t0 = time.perf_counter()
        with torch.no_grad():
            probe_embs = model.encode_texts(texts).cpu()
        scores = torch.softmax(embs @ probe_embs.t(), dim=-1)[:, 1].numpy()
        elapsed = time.perf_counter() - t0

        auc = roc_auc_score(labels[label_key], scores) if label_key else None
        auc_txt = f"{auc:.3f}" if auc is not None else "—"

        top = int(np.argmax(scores))
        row = df.iloc[top]
        grade = next((g for g in "BCDEFG" if row.get(f"grade_{g}", 0) > 0.5), "A")
        # Feature values are the preprocessed [0, 1] scale, not raw dollars/percent.
        desc = (f"grade {grade}  dti={row.get('dti', float('nan')):.2f}  "
                f"revol={row.get('revol_util', float('nan')):.2f}  "
                f"inc={row.get('annual_inc', float('nan')):.2f}  "
                f"open_acc={row.get('open_acc', float('nan')):.2f}")
        print(f"{name:<32}{elapsed * 1000:>7.0f}ms{auc_txt:>9}   {desc}")

    print("\nEvery row above used the same frozen embeddings and the same weights.")
    print("The only thing that changed between them was the sentence.")


if __name__ == "__main__":
    main()
