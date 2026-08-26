#!/usr/bin/env python
"""Reproduce Table VI — zero-shot sensitivity to probe phrasing.

    python scripts/ablation_probe.py

Same encoder, same embeddings, same rows for every line of the table. Only the
probe text changes, which is the point: if the numbers move, the probe is doing
the work.

Two of the three published rows are fully offline and deterministic:

  Brief keyword   hard-coded in fomo/probes/lendingclub.py
  GPT-4o          the default probes, which GPT-4o wrote — also hard-coded

The Qwen3-8B row calls a live endpoint. Its probes were sampled at temperature
0.3 and were not archived, so ``--generate-probes`` will produce *a* Qwen3-8B
row rather than the exact published one. See docs/REPRODUCIBILITY.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fomo import config as C
from fomo.dataset import load_dataset
from fomo.probes import lendingclub as P
from fomo.train import load_run


def zero_shot_auc(embs, labels, probe_texts, model, device="cpu", negate=False) -> float:
    model = model.to(device).eval()
    with torch.no_grad():
        probe_embs = model.encode_texts(probe_texts).cpu()
    scores = torch.softmax(embs @ probe_embs.t(), dim=-1)[:, 1].numpy()
    return float(roc_auc_score(labels, 1.0 - scores if negate else scores))


def zero_shot_spearman(embs, targets, probe_texts, model, device="cpu", negate=False) -> float:
    """Rank by h(u) = u.v_high - u.v_low, the same score FoMo-Pairwise ranks on."""
    model = model.to(device).eval()
    with torch.no_grad():
        probe_embs = model.encode_texts(probe_texts).cpu()  # [low, high]
    scores = (embs @ probe_embs[1] - embs @ probe_embs[0]).numpy()
    rho, _ = spearmanr(targets, -scores if negate else scores)
    return float(rho)


def generate_probes(tasks: list[str]) -> dict[str, list[str]]:
    """Ask the configured LLM endpoint to write probes for each task."""
    from openai import OpenAI

    from fomo.data import descriptions as D

    client = OpenAI(base_url=D.LLM_BASE_URL, api_key=D.LLM_API_KEY, timeout=60.0)
    system = (
        "You are a financial data expert. When given a task description and example "
        "borrower profiles, generate exactly two probe descriptions as JSON. For "
        'classification tasks return ONLY a JSON object with keys "negative_class_description" '
        'and "positive_class_description". For regression tasks return ONLY a JSON object with '
        'keys "low_anchor_description" and "high_anchor_description". No explanation, no preamble.'
    )

    out: dict[str, list[str]] = {}
    for task in tasks:
        is_reg = task == "int_rate"
        if is_reg:
            prompt = P.PROBE_PROMPT_REGRESSION
            keys = ("low_anchor_description", "high_anchor_description")
        else:
            prompt = P.PROBE_PROMPT_CLASSIFICATION.format(
                task_desc=P.PROBE_TASK_DESCRIPTIONS[task],
                examples_block="\n".join(f"  - {t}" for t in P.PROBES[task]),
            )
            keys = ("negative_class_description", "positive_class_description")
        prompt += f'\n\nReturn ONLY valid JSON with keys "{keys[0]}" and "{keys[1]}".'

        print(f"  generating probe for {task} ...")
        resp = client.chat.completions.create(
            model=D.LLM_MODEL,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": prompt}],
            temperature=0.3,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):  # some servers wrap JSON in a fence
            raw = re.sub(r"\n?```$", "", re.sub(r"^```[a-z]*\n?", "", raw).strip())
        parsed = json.loads(raw)
        out[task] = [parsed[keys[0]], parsed[keys[1]]]
        print(f"    low/neg : {out[task][0][:70]}...")
        print(f"    high/pos: {out[task][1][:70]}...")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptions", default="qwen3-8b",
                    choices=["template", "qwen3-8b", "gpt-4o"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--generate-probes", action="store_true",
                    help="add a live LLM-probe row (needs FOMO_LLM_* env vars)")
    ap.add_argument("--include-negation", action="store_true",
                    help="add the polarity-swap diagnostic row (not in the paper)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_dir = C.run_dir(args.descriptions)
    model = load_run(run_dir, device="cpu")
    embs = torch.load(run_dir / "test_embeddings.pt", map_location="cpu").float()

    data = load_dataset(descriptions=args.descriptions)
    test_idx = data["test_idx"]
    labels = {k: v[test_idx] for k, v in data["labels"].items()}
    reg_target = np.asarray(data["regression_target"])[test_idx]

    tasks = [
        ("loan_default", "Loan Default (AUC)", "auc"),
        ("high_int_rate", "High Int. Rate (AUC)", "auc"),
        ("int_rate", "Int. Rate Reg (rho)", "spearman"),
    ]

    styles = [("Brief keyword", P.PROBES_BRIEF, False)]
    if args.generate_probes:
        from fomo.data import descriptions as D
        styles.append((f"LLM ({D.LLM_MODEL})", generate_probes([t[0] for t in tasks]), False))
    styles.append(("GPT-4o (default)", P.PROBES_GPT4O, False))
    if args.include_negation:
        styles.append(("Negation (diagnostic)", P.PROBES_NEGATION, True))

    print("\n" + "=" * 72)
    print(f"Table VI — zero-shot metric by probe style ({args.descriptions} encoder)")
    print("=" * 72)
    print(f"{'Probe style':<24}" + "".join(f"{t[1]:>22}" for t in tasks))
    print("-" * 72)

    results: dict = {}
    for name, probes, negate in styles:
        row = {}
        for task, col, metric in tasks:
            if metric == "auc":
                row[col] = zero_shot_auc(embs, labels[task], probes[task], model,
                                         args.device, negate)
            else:
                row[col] = zero_shot_spearman(embs, reg_target, probes[task], model,
                                              args.device, negate)
        results[name] = row
        print(f"{name:<24}" + "".join(f"{row[t[1]]:>22.4f}" for t in tasks))

    print("\nLaTeX body:")
    best = {t[1]: max(results[s][t[1]] for s in results) for t in tasks}
    for name, row in results.items():
        cells = [(f"$\\mathbf{{{row[t[1]]:.3f}}}$" if abs(row[t[1]] - best[t[1]]) < 1e-9
                  else f"${row[t[1]]:.3f}$") for t in tasks]
        print(f"{name} & " + " & ".join(cells) + r" \\")

    out = Path(args.out) if args.out else C.RESULTS_DIR / "ablation_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults -> {out}")


if __name__ == "__main__":
    main()
