#!/usr/bin/env python
"""Generate LLM training descriptions for the LendingClub training split.

    export FOMO_LLM_BASE_URL=http://localhost:8000/v1
    export FOMO_LLM_API_KEY=...            # "EMPTY" for a local vLLM/Ollama server
    export FOMO_LLM_MODEL=Qwen/Qwen3-8B
    python scripts/generate_descriptions.py --generator qwen3-8b

Only the training split is generated: test rows never need a description, since
FoMo infers from features alone. Descriptions for test rows in the cache file are
the template ones, kept only so the file lines up with the sample row-for-row.

Generation is resumable — one JSON per row is written under
``data/lendingclub/llm_jsons_<generator>/`` and existing files are skipped.

The endpoint sees only quantile-binned qualitative signals ("high DTI",
"exceptional FICO range"), never raw feature values.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fomo import config as C
from fomo.data import descriptions as D
from fomo.dataset import build_sample, get_split, raw_dataframe
from fomo.data.prepare_lendingclub import prepare_lendingclub


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", default="qwen3-8b", choices=["qwen3-8b", "gpt-4o"],
                    help="names the output cache; the actual model comes from FOMO_LLM_MODEL")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None,
                    help="generate only the first N training rows (for a smoke test)")
    ap.add_argument("--min-success", type=float, default=0.95,
                    help="abort without writing if fewer than this fraction of rows "
                         "were generated (guards against a dead endpoint)")
    args = ap.parse_args()

    print(f"Endpoint : {D.LLM_BASE_URL}")
    print(f"Model    : {D.LLM_MODEL}")
    print(f"Cache    : {C.DESC_JSON_DIRS[args.generator]}")
    if D.LLM_API_KEY == "EMPTY":
        print("Note: FOMO_LLM_API_KEY unset — fine for a local server, not for a hosted API.")

    build_sample()
    data = prepare_lendingclub(str(C.LC_SAMPLE_CSV))
    n = len(data["features"])
    train_idx, _ = get_split(n, stratify=data["labels"]["loan_default"])

    raw = raw_dataframe()
    df_train = raw.iloc[train_idx].copy()
    if args.limit:
        df_train = df_train.iloc[:args.limit]
    # Original CSV row index as the id, so the cache survives a sample rebuild.
    df_train["_uid"] = df_train["_lc_orig_idx"].astype(str)

    # Bins come from the training split only — no test statistics leak in.
    payload_fn = D.make_payload_fn(raw.iloc[train_idx].reset_index(drop=True))

    print(f"\nGenerating {len(df_train):,} descriptions with {args.workers} workers ...")
    gen = D.DescriptionGenerator(C.DESC_JSON_DIRS[args.generator], num_workers=args.workers)
    gen.generate(df_train, id_col="_uid", payload_fn=payload_fn)

    llm_texts = gen.load(df_train, id_col="_uid")
    n_ok = sum(1 for t in llm_texts if t)
    print(f"  {n_ok:,}/{len(llm_texts):,} rows have a usable description")

    # Refuse to write a cache that is mostly (or entirely) template text. Without
    # this, a dead endpoint produces a file named `descriptions_<generator>.txt`
    # that contains no generated text at all, and a later `train.py --descriptions
    # <generator>` would silently train on templates while reporting otherwise.
    frac = n_ok / max(len(llm_texts), 1)
    if frac < args.min_success:
        raise SystemExit(
            f"\nAborting: only {frac:.1%} of rows were generated "
            f"(need >= {args.min_success:.0%}).\n"
            f"Nothing was written to {C.DESC_FILES[args.generator]}, so no run can "
            f"mistake template text for '{args.generator}' output.\n"
            f"Check {gen._error_log} and your FOMO_LLM_* settings, then re-run — "
            f"already-generated rows are cached and will be skipped."
        )

    # Splice LLM text into the training positions; leave the rest as template.
    merged = list(data["descriptions"])
    for local_i, global_i in enumerate(train_idx[:len(llm_texts)]):
        if llm_texts[local_i]:
            merged[global_i] = llm_texts[local_i]

    out = C.DESC_FILES[args.generator]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(t.replace("\n", " ").replace("\t", " ") for t in merged),
                   encoding="utf-8")
    print(f"  wrote {out}")
    print(f"\nNext: python scripts/train.py --descriptions {args.generator}")


if __name__ == "__main__":
    main()
