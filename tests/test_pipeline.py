"""Smoke tests: `pytest tests/`.

Tests that need only code run anywhere. Tests that need the LendingClub sample
or a trained encoder skip themselves when those are absent, so a fresh clone can
still check that the implementation is sane before downloading 500MB.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fomo import config as C
from fomo.evaluate import agg, sample_support, sample_support_regression
from fomo.fewshot.pairwise import (
    _anchor_calibrate, _fit_bradley_terry, _pairs_from_anchors, _pairs_from_values,
    _sample_pairs,
)
from fomo.probes import CLASSIFICATION_TASKS, PROBES, TARGET_CLASS

needs_sample = pytest.mark.skipif(
    not C.LC_SAMPLE_CSV.exists(), reason="LendingClub sample not built")
needs_encoder = pytest.mark.skipif(
    not (C.run_dir("qwen3-8b") / "encoder.pt").exists(), reason="encoder not downloaded")


# ── Probes ───────────────────────────────────────────────────────────────────

def test_every_task_has_a_probe():
    for task in CLASSIFICATION_TASKS:
        assert task in PROBES and len(PROBES[task]) >= 2
    assert len(PROBES["int_rate_3class"]) == 3
    assert len(PROBES["int_rate"]) == 2


def test_binary_probes_target_class_one():
    for task, idx in TARGET_CLASS.items():
        assert idx == 1, f"{task}: probe[1] must be the positive class"


def test_probes_carry_no_label_words():
    """A probe describes a class; it must not smuggle in the answer column."""
    banned = ["loan_status", "charged off=1", "int_rate=", "label="]
    for task, texts in PROBES.items():
        for t in texts:
            low = t.lower()
            assert not any(b in low for b in banned), f"{task} probe leaks a label token"


# ── Pair construction and Bradley-Terry ──────────────────────────────────────

def test_sample_pairs_never_self_pairs():
    for n, cap in [(10, 1000), (500, 200)]:
        i, j = _sample_pairs(n, cap, seed=0)
        assert (i != j).all()
        assert len(i) <= max(cap, n * (n - 1) // 2)


def test_sample_pairs_is_seeded():
    a = _sample_pairs(500, 100, seed=7)
    b = _sample_pairs(500, 100, seed=7)
    c = _sample_pairs(500, 100, seed=8)
    assert np.array_equal(a[0], b[0])
    assert not np.array_equal(a[0], c[0])


def test_pairs_from_values_label_matches_target_order():
    rng = np.random.default_rng(0)
    embs = rng.normal(size=(40, 8)).astype(np.float32)
    values = rng.normal(size=40).astype(np.float32)
    diff, labels, weights = _pairs_from_values(embs, values, seed=0)
    assert diff.shape[1] == 8
    assert set(np.unique(labels)) <= {0.0, 1.0}
    assert (weights > 0).all()


def test_bradley_terry_recovers_a_planted_direction():
    """Rank by a known linear score; the fitted w should agree with it."""
    rng = np.random.default_rng(0)
    w_true = np.zeros(16, dtype=np.float32)
    w_true[0] = 1.0
    embs = rng.normal(size=(300, 16)).astype(np.float32)
    values = embs @ w_true

    diff, labels, weights = _pairs_from_values(embs, values, max_pairs=5000, seed=0)
    w_fit = _fit_bradley_terry(diff, labels, weights)

    cos = float(w_fit @ w_true / (np.linalg.norm(w_fit) * np.linalg.norm(w_true)))
    assert cos > 0.9, f"recovered direction only cos={cos:.3f} from the planted one"


def test_anchor_pairs_follow_probe_similarity():
    """With no labels at all, pair order must track the probe-similarity gap."""
    rng = np.random.default_rng(0)
    embs = rng.normal(size=(200, 12)).astype(np.float32)
    t_high = rng.normal(size=12).astype(np.float32)
    t_low = rng.normal(size=12).astype(np.float32)

    diff, labels, _ = _pairs_from_anchors(embs, t_high, t_low, max_pairs=2000, seed=0)
    w = _fit_bradley_terry(diff, labels, np.ones(len(labels), dtype=np.float32))

    truth = embs @ (t_high - t_low)
    from scipy.stats import spearmanr
    assert spearmanr(truth, embs @ w).statistic > 0.9


def test_anchor_calibrate_maps_anchors_to_their_values():
    w = np.array([1.0, 0.0, 0.0])
    t_high, t_low = np.array([2.0, 0, 0]), np.array([0.5, 0, 0])
    out = _anchor_calibrate(w, t_high, t_low, y_high=0.75, y_low=0.07,
                            raw_scores=np.array([2.0, 0.5]))
    assert np.allclose(out, [0.75, 0.07])


def test_anchor_calibrate_passes_through_indistinguishable_anchors():
    w = np.array([0.0, 1.0])
    raw = np.array([1.0, 2.0, 3.0])
    out = _anchor_calibrate(w, np.array([1.0, 0.0]), np.array([2.0, 0.0]), 1.0, 0.0, raw)
    assert np.array_equal(out, raw)


# ── Evaluation protocol ──────────────────────────────────────────────────────

def test_support_is_class_balanced_and_disjoint_from_query():
    y = np.array([0] * 80 + [1] * 20)
    sup, qry = sample_support(y, k=4, seed=42, n_classes=2)
    assert len(sup) == 8
    assert (y[sup] == 0).sum() == 4 and (y[sup] == 1).sum() == 4
    assert set(sup).isdisjoint(set(qry))
    assert len(sup) + len(qry) == len(y)


def test_support_sampling_is_reproducible():
    y = np.array([0] * 80 + [1] * 20)
    a, _ = sample_support(y, 4, seed=42)
    b, _ = sample_support(y, 4, seed=42)
    c, _ = sample_support(y, 4, seed=43)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_regression_support_is_uniform_and_disjoint():
    sup, qry = sample_support_regression(1000, k=16, seed=42)
    assert len(sup) == 16 and len(set(sup)) == 16
    assert set(sup).isdisjoint(set(qry))
    assert len(sup) + len(qry) == 1000


def test_agg_skips_nan_per_key():
    got = agg([{"auc": 0.6, "ap": float("nan")}, {"auc": 0.8, "ap": 0.5}])
    assert got["auc"]["mean"] == pytest.approx(0.7)
    assert got["ap"]["mean"] == pytest.approx(0.5)


# ── Data pipeline ────────────────────────────────────────────────────────────

@needs_sample
def test_sample_shape_and_label_rates():
    from fomo.data.prepare_lendingclub import prepare_lendingclub

    data = prepare_lendingclub(str(C.LC_SAMPLE_CSV))
    n, d = data["features"].shape
    assert (n, d) == (100_000, 75)
    assert data["labels"]["loan_default"].mean() == pytest.approx(0.199, abs=0.005)
    assert data["labels"]["high_int_rate"].mean() == pytest.approx(0.49, abs=0.02)
    assert set(np.unique(data["labels"]["int_rate_3class"])) == {0, 1, 2}


@needs_sample
def test_features_are_normalised_and_finite():
    from fomo.data.prepare_lendingclub import prepare_lendingclub

    x = prepare_lendingclub(str(C.LC_SAMPLE_CSV))["features"]
    assert torch.isfinite(x).all()
    assert float(x.min()) >= -1e-6 and float(x.max()) <= 1 + 1e-6


@needs_sample
def test_held_out_target_is_absent_from_features():
    """int_rate is the regression target and the source of two labels — it must
    not appear in the encoder input, or every result is leakage."""
    from fomo.data.prepare_lendingclub import HELD_OUT, prepare_lendingclub

    data = prepare_lendingclub(str(C.LC_SAMPLE_CSV))
    assert HELD_OUT not in data["feature_cols"]


@needs_sample
def test_template_descriptions_are_deterministic():
    from fomo.data.prepare_lendingclub import prepare_lendingclub

    a = prepare_lendingclub(str(C.LC_SAMPLE_CSV))["descriptions"]
    b = prepare_lendingclub(str(C.LC_SAMPLE_CSV))["descriptions"]
    assert a == b
    assert all(len(t) > 50 for t in a[:100])


@needs_sample
def test_split_is_stratified_and_disjoint():
    from fomo.dataset import get_split
    from fomo.data.prepare_lendingclub import prepare_lendingclub

    data = prepare_lendingclub(str(C.LC_SAMPLE_CSV))
    y = data["labels"]["loan_default"]
    train_idx, test_idx = get_split(len(y), stratify=y)
    assert len(train_idx) == 80_000 and len(test_idx) == 20_000
    assert set(train_idx).isdisjoint(set(test_idx))
    assert y[train_idx].mean() == pytest.approx(y[test_idx].mean(), abs=0.005)


# ── End to end, needs the released checkpoint ────────────────────────────────

@needs_sample
@needs_encoder
def test_zero_shot_matches_published_auc():
    from sklearn.metrics import roc_auc_score

    from fomo.dataset import load_dataset
    from fomo.train import load_run

    run_dir = C.run_dir("qwen3-8b")
    model = load_run(run_dir, device="cpu")
    embs = torch.load(run_dir / "test_embeddings.pt", map_location="cpu").float()
    data = load_dataset(descriptions="template")
    test_idx = data["test_idx"]

    expected = {"loan_default": 0.6385, "high_int_rate": 0.7410}
    for task, want in expected.items():
        with torch.no_grad():
            probe_embs = model.encode_texts(PROBES[task]).cpu()
        scores = torch.softmax(embs @ probe_embs.t(), dim=-1)[:, 1].numpy()
        got = roc_auc_score(data["labels"][task][test_idx], scores)
        assert got == pytest.approx(want, abs=1e-3), f"{task}: {got:.4f} != {want}"
