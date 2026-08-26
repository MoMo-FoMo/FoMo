#!/usr/bin/env python
"""Reproduce Table II — LendingClub K-shot classification and regression.

    python scripts/evaluate.py --descriptions qwen3-8b --device cuda

Writes results/lendingclub_<descriptions>.json plus a Markdown report. Add
--quick to run a reduced grid while checking the setup works.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fomo import config as C
from fomo import tables
from fomo.dataset import load_dataset
from fomo.evaluate import evaluate_classification, evaluate_regression, set_seed
from fomo.models.clip_model import get_user_embeddings
from fomo.probes import CLASSIFICATION_TASKS
from fomo.train import load_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptions", default="qwen3-8b",
                    choices=["template", "qwen3-8b", "gpt-4o"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tasks", default=",".join(CLASSIFICATION_TASKS),
                    help="comma-separated classification tasks, or 'none'")
    ap.add_argument("--no-regression", action="store_true")
    ap.add_argument("--no-baselines", action="store_true",
                    help="FoMo methods only — much faster, useful for a smoke test")
    ap.add_argument("--quick", action="store_true",
                    help="K in {4, 16} and no baselines")
    ap.add_argument("--k-shots", default=None,
                    help="comma-separated K values (default: the full published grid)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    k_shots = C.K_SHOTS
    if args.quick:
        k_shots = [4, 16]
        args.no_baselines = True
    if args.k_shots:
        k_shots = [int(k) for k in args.k_shots.split(",")]

    set_seed(C.SEED_BASE)
    run_dir = C.run_dir(args.descriptions)
    if not (run_dir / "encoder.pt").exists():
        raise SystemExit(
            f"No trained encoder at {run_dir}.\n"
            f"Run `python scripts/train.py --descriptions {args.descriptions}` first."
        )

    print(f"Device       : {args.device}")
    print(f"Descriptions : {args.descriptions}")
    print(f"Encoder      : {run_dir}")
    print(f"K-shots      : {k_shots}   seeds: {C.SEED_BASE}..{C.SEED_BASE + C.N_SEEDS - 1}")

    data = load_dataset(descriptions=args.descriptions)
    train_idx, test_idx = data["train_idx"], data["test_idx"]
    feats_train_t = data["features"][train_idx]
    feats_test_t = data["features"][test_idx]

    model = load_run(run_dir, device="cpu")

    # Cached test embeddings, when present, are the ones the paper's numbers were
    # computed from; recomputing gives the same values but costs a forward pass.
    emb_file = run_dir / "test_embeddings.pt"
    if emb_file.exists():
        embs_test = torch.load(emb_file, map_location="cpu").float()
        print(f"  [emb] loaded cached test embeddings {tuple(embs_test.shape)}")
    else:
        embs_test = get_user_embeddings(model, feats_test_t, device=args.device)
    embs_train = get_user_embeddings(model, feats_train_t, device=args.device)
    model = model.cpu()

    feats_train = feats_train_t.detach().numpy()
    feats_test = feats_test_t.detach().numpy()
    labels = {k: v[test_idx] for k, v in data["labels"].items()}

    results: dict = {
        "_meta": {
            "descriptions": args.descriptions,
            "encoder_tag": C.encoder_tag(),
            "k_shots": k_shots,
            "n_seeds": C.N_SEEDS,
            "seed_base": C.SEED_BASE,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "baselines": not args.no_baselines,
        }
    }
    t0 = time.perf_counter()

    tasks = [] if args.tasks == "none" else [t.strip() for t in args.tasks.split(",")]
    if tasks:
        print("\n" + "=" * 64 + "\nClassification\n" + "=" * 64)
        results["classification"] = evaluate_classification(
            model, embs_test, embs_train, feats_test, feats_train, labels, tasks,
            device=args.device, k_shots=k_shots, include_baselines=not args.no_baselines)

    if not args.no_regression:
        print("\n" + "=" * 64 + "\nRegression (interest rate)\n" + "=" * 64)
        results["regression"] = evaluate_regression(
            model, embs_test, embs_train, feats_test, feats_train,
            np.asarray(data["regression_target"])[test_idx],
            device=args.device, k_shots=k_shots, include_baselines=not args.no_baselines)

    results["_meta"]["elapsed_s"] = time.perf_counter() - t0

    out = Path(args.out) if args.out else C.RESULTS_DIR / f"lendingclub_{args.descriptions}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults -> {out}")

    report = tables.render_report(out, out.with_suffix(".md"))
    print("\n" + report)


if __name__ == "__main__":
    main()
