"""Paths and experiment constants for the LendingClub release of FoMo.

Every number in the paper's LendingClub tables is produced with the constants
below. They are collected here so that a reproduction run cannot silently drift
from the published configuration.
"""

from __future__ import annotations

import os
from pathlib import Path

# ── Repository layout ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("FOMO_DATA_DIR", ROOT / "data"))
CKPT_DIR = Path(os.environ.get("FOMO_CKPT_DIR", ROOT / "checkpoints"))
RESULTS_DIR = Path(os.environ.get("FOMO_RESULTS_DIR", ROOT / "results"))

# Raw Kaggle download (see scripts/prepare_data.py)
LC_RAW_CSV = DATA_DIR / "lendingclub" / "accepted_2007_to_2018Q4.csv"
# 100K-row working sample derived from it
LC_SAMPLE_CSV = DATA_DIR / "lendingclub" / "lc_sample.csv"
SPLIT_FILE = DATA_DIR / "lendingclub" / "split_idx.pt"

# Training-description caches, one per generator (Table VII compares the three)
DESC_FILES = {
    "template": DATA_DIR / "lendingclub" / "descriptions_template.txt",
    "qwen3-8b": DATA_DIR / "lendingclub" / "descriptions_qwen3_8b.txt",
    "gpt-4o": DATA_DIR / "lendingclub" / "descriptions_gpt4o.txt",
}
# Per-row JSON cache written by the LLM generator (resumable)
DESC_JSON_DIRS = {
    "qwen3-8b": DATA_DIR / "lendingclub" / "llm_jsons_qwen3_8b",
    "gpt-4o": DATA_DIR / "lendingclub" / "llm_jsons_gpt4o",
}

# ── Sampling ─────────────────────────────────────────────────────────────────
# The sample is drawn from the first 200K rows of the raw CSV, restricted to
# resolved loans, then subsampled to 100K with this seed. Both the row limit and
# the seed matter: changing either produces a different 100K sample and hence
# different numbers.
LC_SCAN_ROWS = 200_000
LC_SAMPLE_SIZE = 100_000
LC_SAMPLE_SEED = 42

TEST_SIZE = 0.2  # 80/20 train/test, stratified on loan_default

# ── Evaluation protocol ──────────────────────────────────────────────────────
# K-shot grid actually evaluated. The paper's tables report the {0, 4, 8, 16, 32}
# subset; the rest are computed too and land in the JSON.
K_SHOTS = [1, 2, 4, 8, 16, 32, 64]
PAPER_K_SHOTS = [4, 8, 16, 32]  # columns shown in Table II (plus K=0)
N_SEEDS = 5
SEED_BASE = 42  # seeds are SEED_BASE .. SEED_BASE + N_SEEDS - 1

# ── Model / training hyperparameters ─────────────────────────────────────────
# NOTE: n_blocks = 6. The camera-ready text says "4-block residual MLP" in the
# implementation-details paragraph; the checkpoint that produced every published
# LendingClub number has 6 blocks. See docs/REPRODUCIBILITY.md.
ENCODER_TYPE = "v2"
HIDDEN_DIM = 256
N_BLOCKS = 6
DROPOUT = 0.1
TEXT_ENCODER = "all-mpnet-base-v2"
N_UNFREEZE_TEXT_LAYERS = 2

CLIP_EPOCHS = 200
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.05
PATIENCE = 20

# ── FoMo-Pairwise ────────────────────────────────────────────────────────────
N_SYNTHETIC_PAIRS = 10_000  # N_synth in the paper
SUPERVISED_PAIR_WEIGHT = 10.0  # alpha_ij for labelled pairs
RESIDUAL_RIDGE_AT = 8  # K_r — ridge correction switches on at K >= 8

# Anchor target values on the preprocessed [0, 1] int_rate scale.
# Low anchor  = grade A/B borrower (~7% raw APR)  -> 0.07
# High anchor = grade D/E borrower (~25% raw APR) -> 0.75
Y_LOW, Y_HIGH = 0.07, 0.75


def encoder_tag() -> str:
    """Filesystem-safe tag encoding the training-relevant hyperparameters."""
    tag = f"{ENCODER_TYPE}_h{HIDDEN_DIM}"
    if ENCODER_TYPE == "v2":
        tag += f"_b{N_BLOCKS}_d{DROPOUT:.2f}"
    if N_UNFREEZE_TEXT_LAYERS > 0:
        tag += f"_u{N_UNFREEZE_TEXT_LAYERS}"
    return tag


def run_dir(descriptions: str = "qwen3-8b") -> Path:
    """Checkpoint directory for one (description-generator, encoder-config) run."""
    return CKPT_DIR / "lendingclub" / descriptions / encoder_tag()
