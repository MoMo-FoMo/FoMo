#!/usr/bin/env python
"""Reproduce Table VII — how the training-description generator affects the
learned representation.

    python scripts/ablation_descriptions.py --device cuda

Three encoders, identical in every respect except the text they were aligned
against during contrastive training: deterministic templates, Qwen3-8B, GPT-4o.
Each is then evaluated with the *same* probes on the *same* rows.

Cells reported, matching the paper:
  K=0        FoMo-Zero for classification, FoMo-Pairwise (zero-shot) for regression
  K=16, 32   FoMo-Pairwise for both

Requires all three checkpoints — train each with
`python scripts/train.py --descriptions {template,qwen3-8b,gpt-4o}`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fomo import config as C
from fomo.dataset import load_dataset
from fomo.evaluate import sample_support, sample_support_regression, set_seed
from fomo.fewshot.pairwise import (
    FomoPairwiseClassifier, SupervisedPairwiseRanker, TextGuidedPairwiseRanker,
)
from fomo.models.clip_model import get_user_embeddings
from fomo.probes import PROBES
from fomo.train import load_run

GENERATORS = ["template", "qwen3-8b", "gpt-4o"]
DISPLAY = {"template": "Template", "qwen3-8b": "Qwen3-8B", "gpt-4o": "GPT-4o"}
CLS_TASKS = ["loan_default", "high_int_rate"]
K_VALUES = [0, 16, 32]


def _zero_shot_auc(embs, y, probe_embs) -> float:
    return float(roc_auc_score(y, torch.softmax(embs @ probe_embs.t(), dim=-1)[:, 1].numpy()))


def evaluate_one(kind: str, data: dict, device: str) -> dict:
    run_dir = C.run_dir(kind)
    if not (run_dir / "encoder.pt").exists():
        raise SystemExit(f"Missing checkpoint for '{kind}' at {run_dir}")

    model = load_run(run_dir, device="cpu")
    train_idx, test_idx = data["train_idx"], data["test_idx"]

    emb_file = run_dir / "test_embeddings.pt"
    embs_test = (torch.load(emb_file, map_location="cpu").float() if emb_file.exists()
                 else get_user_embeddings(model, data["features"][test_idx], device=device))
    embs_train = get_user_embeddings(model, data["features"][train_idx], device=device)
    model = model.cpu()

    row: dict = {}

    for task in CLS_TASKS:
        y = data["labels"][task][test_idx]
        probe_texts = PROBES[task]
        model_dev = model.to(device).eval()
        with torch.no_grad():
            probe_embs = model_dev.encode_texts(probe_texts).cpu()
        model.cpu()

        row[f"{task}_k0"] = _zero_shot_auc(embs_test, y, probe_embs)

        clf = FomoPairwiseClassifier(model, list(probe_texts), device=device)
        for k in [k for k in K_VALUES if k > 0]:
            aucs = []
            for seed in range(C.SEED_BASE, C.SEED_BASE + C.N_SEEDS):
                sup_idx, qry_idx = sample_support(y, k, seed, n_classes=2)
                scores = clf.fit_predict(
                    embs_test[sup_idx], y[sup_idx].tolist(), embs_train, embs_test[qry_idx],
                    n_synthetic=C.N_SYNTHETIC_PAIRS,
                    supervised_weight=C.SUPERVISED_PAIR_WEIGHT, seed=seed)
                aucs.append(roc_auc_score(y[qry_idx], scores))
            row[f"{task}_k{k}"] = float(np.mean(aucs))

    # Regression (Spearman rho on the held-out interest rate)
    from scipy.stats import spearmanr

    y_reg = np.asarray(data["regression_target"])[test_idx]
    low_text, high_text = PROBES["int_rate"]

    tgpr = TextGuidedPairwiseRanker(model, high_text, low_text, device=device,
                                    y_high=C.Y_HIGH, y_low=C.Y_LOW)
    rhos = [spearmanr(y_reg, tgpr.fit_predict(embs_train, embs_test, seed=s)).statistic
            for s in range(C.SEED_BASE, C.SEED_BASE + C.N_SEEDS)]
    row["int_rate_k0"] = float(np.mean(rhos))

    for k in [k for k in K_VALUES if k > 0]:
        rhos = []
        for seed in range(C.SEED_BASE, C.SEED_BASE + C.N_SEEDS):
            sup_idx, qry_idx = sample_support_regression(len(y_reg), k, seed)
            ranker = SupervisedPairwiseRanker(model, high_text, low_text, device=device,
                                              y_high=C.Y_HIGH, y_low=C.Y_LOW)
            pred = ranker.fit_predict(
                embs_test[sup_idx], y_reg[sup_idx], embs_train, embs_test[qry_idx],
                residual_ridge_at=C.RESIDUAL_RIDGE_AT, n_synthetic=C.N_SYNTHETIC_PAIRS,
                supervised_weight=C.SUPERVISED_PAIR_WEIGHT, seed=seed)
            rhos.append(spearmanr(y_reg[qry_idx], pred).statistic)
        row[f"int_rate_k{k}"] = float(np.mean(rhos))

    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--generators", default=",".join(GENERATORS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    set_seed(C.SEED_BASE)
    generators = [g.strip() for g in args.generators.split(",")]

    # The three encoders differ only in training text, so features, labels and
    # the split are shared — load them once.
    data = load_dataset(descriptions="template")

    results = {}
    for kind in generators:
        print(f"\n=== {DISPLAY.get(kind, kind)} encoder ===")
        results[kind] = evaluate_one(kind, data, args.device)
        for key, val in results[kind].items():
            print(f"  {key:<22} {val:.4f}")

    cols = [("loan_default", "Loan Default (AUC)"),
            ("high_int_rate", "High Int. Rate (AUC)"),
            ("int_rate", "Int. Rate Reg (rho)")]

    print("\n" + "=" * 78)
    print("Table VII — impact of training description on FoMo representation quality")
    print("=" * 78)
    print(f"{'Description':<14}{'K':>4}" + "".join(f"{c[1]:>22}" for c in cols))
    print("-" * 78)
    for kind in generators:
        for k in K_VALUES:
            label = DISPLAY.get(kind, kind) if k == K_VALUES[0] else ""
            cells = "".join(f"{results[kind][f'{t}_k{k}']:>22.4f}" for t, _ in cols)
            print(f"{label:<14}{k:>4}" + cells)

    print("\nLaTeX body:")
    best = {(t, k): max(results[g][f"{t}_k{k}"] for g in generators)
            for t, _ in cols for k in K_VALUES}
    for kind in generators:
        for k in K_VALUES:
            cells = []
            for t, _ in cols:
                v = results[kind][f"{t}_k{k}"]
                cells.append(f"$\\mathbf{{{v:.3f}}}$" if abs(v - best[(t, k)]) < 1e-9
                             else f"${v:.3f}$")
            prefix = (f"\\multirow{{3}}{{*}}{{{DISPLAY.get(kind, kind)}}}"
                      if k == K_VALUES[0] else "")
            print(f"{prefix} & ${k}$ & " + " & ".join(cells) + r" \\")

    out = Path(args.out) if args.out else C.RESULTS_DIR / "ablation_descriptions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults -> {out}")


if __name__ == "__main__":
    main()
