"""Loading the LendingClub working set: sample, split, features, descriptions.

The 100K sample and the 80/20 split are both derived deterministically from the
raw Kaggle CSV, and both are cached to disk. Any reproduction must reuse the
*same* sample and split or the numbers will not line up — different rows means
different quantile bins, different probe calibration, different everything.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

from . import config as C
from .data.prepare_lendingclub import RESOLVED_STATUSES, prepare_lendingclub


def build_sample(force: bool = False) -> Path:
    """Derive the 100K working sample from the raw Kaggle CSV.

    Only the first ``LC_SCAN_ROWS`` rows are scanned — the full file is 1.6GB and
    2.2M rows, and the paper's sample was drawn from that prefix. Rows are then
    filtered to resolved loans (so a default label exists) and subsampled.
    """
    if C.LC_SAMPLE_CSV.exists() and not force:
        print(f"  [sample] reusing {C.LC_SAMPLE_CSV}")
        return C.LC_SAMPLE_CSV
    if not C.LC_RAW_CSV.exists():
        raise FileNotFoundError(
            f"Raw LendingClub CSV not found at {C.LC_RAW_CSV}.\n"
            "Download it from https://www.kaggle.com/datasets/wordsforthewise/lending-club\n"
            f"and place accepted_2007_to_2018Q4.csv at {C.LC_RAW_CSV}."
        )
    print(f"  [sample] scanning first {C.LC_SCAN_ROWS:,} rows of {C.LC_RAW_CSV.name} ...")
    df = pd.read_csv(str(C.LC_RAW_CSV), low_memory=False, nrows=C.LC_SCAN_ROWS)
    df = df[df["loan_status"].isin(RESOLVED_STATUSES)]
    df = df.dropna(subset=["int_rate"]).sample(
        n=min(C.LC_SAMPLE_SIZE, len(df)), random_state=C.LC_SAMPLE_SEED)
    # Original CSV row index, kept as a stable id so per-row LLM description
    # caches survive the sample being rebuilt.
    df["_lc_orig_idx"] = df.index
    C.LC_SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.LC_SAMPLE_CSV, index=False)
    print(f"  [sample] wrote {len(df):,} rows -> {C.LC_SAMPLE_CSV}")
    return C.LC_SAMPLE_CSV


def get_split(n: int, stratify: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Load, or create and cache, the 80/20 stratified split."""
    if C.SPLIT_FILE.exists():
        saved = torch.load(C.SPLIT_FILE, map_location="cpu")
        train_idx, test_idx = saved["train_idx"].numpy(), saved["test_idx"].numpy()
        print(f"  [split] loaded  train={len(train_idx):,}  test={len(test_idx):,}")
        return train_idx, test_idx

    from sklearn.model_selection import train_test_split

    train_idx, test_idx = train_test_split(
        np.arange(n), test_size=C.TEST_SIZE, random_state=C.SEED_BASE, stratify=stratify)
    C.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train_idx": torch.from_numpy(train_idx),
                "test_idx": torch.from_numpy(test_idx)}, C.SPLIT_FILE)
    print(f"  [split] created train={len(train_idx):,}  test={len(test_idx):,}")
    return train_idx, test_idx


def load_descriptions(kind: str, n_expected: int) -> List[str]:
    """Read a cached description file, one description per line."""
    path = C.DESC_FILES[kind]
    if not path.exists():
        raise FileNotFoundError(
            f"No '{kind}' descriptions at {path}.\n"
            + ("Run `python scripts/prepare_data.py` to build them."
               if kind == "template" else
               f"Run `python scripts/generate_descriptions.py --generator {kind}`.")
        )
    descs = path.read_text(encoding="utf-8").splitlines()
    if len(descs) != n_expected:
        raise ValueError(
            f"{path} has {len(descs)} descriptions but the sample has {n_expected} rows. "
            "The description cache and the sample are out of sync — rebuild one of them."
        )
    return descs


def load_dataset(descriptions: str = "template") -> dict:
    """Everything an experiment needs, assembled and split.

    Returns the feature matrix, per-task labels, regression target, the chosen
    training descriptions, and the train/test indices.
    """
    csv_path = build_sample()
    data = prepare_lendingclub(str(csv_path))
    n = len(data["features"])
    train_idx, test_idx = get_split(n, stratify=data["labels"]["loan_default"])

    data["descriptions"] = (
        data["descriptions"] if descriptions == "template-inline"
        else load_descriptions(descriptions, n)
    )
    data["train_idx"] = train_idx
    data["test_idx"] = test_idx
    data["descriptions_kind"] = descriptions
    return data


def raw_dataframe() -> pd.DataFrame:
    """The un-preprocessed sample, as needed by the description generator."""
    return pd.read_csv(str(C.LC_SAMPLE_CSV), low_memory=False)
