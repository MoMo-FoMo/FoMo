#!/usr/bin/env python
"""Build the LendingClub working set: 100K sample, train/test split, descriptions.

    python scripts/prepare_data.py

Expects the raw Kaggle CSV at data/lendingclub/accepted_2007_to_2018Q4.csv
(see README). Everything it writes is deterministic, so re-running is a no-op.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fomo import config as C
from fomo.data.prepare_lendingclub import make_description, prepare_lendingclub
from fomo.dataset import build_sample, get_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true",
                    help="rebuild the sample even if it already exists")
    args = ap.parse_args()

    print("Preparing LendingClub ...")
    csv_path = build_sample(force=args.force)

    data = prepare_lendingclub(str(csv_path))
    n, d = data["features"].shape
    print(f"  [features] {n:,} rows x {d} columns")
    for task, y in data["labels"].items():
        if len(set(y.tolist())) == 2:
            print(f"  [label] {task:<16} positive rate {y.mean():.1%}")
        else:
            print(f"  [label] {task:<16} {len(set(y.tolist()))} classes")

    train_idx, test_idx = get_split(n, stratify=data["labels"]["loan_default"])

    out = C.DESC_FILES["template"]
    if out.exists():
        print(f"  [desc] reusing {out}")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "\n".join(t.replace("\n", " ").replace("\t", " ") for t in data["descriptions"]),
            encoding="utf-8")
        print(f"  [desc] wrote {len(data['descriptions']):,} template descriptions -> {out}")

    print("\nExample template description:")
    print(f"  {data['descriptions'][int(train_idx[0])]}")
    print("\nDone. Next: `python scripts/train.py`.")


if __name__ == "__main__":
    main()
