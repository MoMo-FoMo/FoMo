"""Feature-type-aware preprocessing for financial tabular data.

Financial columns do not all want the same normalisation, so there is one
pipeline per feature type. Everything lands in [0, 1]:

  Skewed amounts (income, balances)   log1p -> rank/quantile
      Rank normalisation because these have fat tails and spikes at round
      numbers, where min-max would compress almost every row into a sliver.
  Counts (delinquencies, open lines)  log1p -> min-max
      Zero is meaningful and common, so the log keeps it at zero.
  Bounded continuous (DTI, rates)     clip(p1, p99) -> min-max
  One-hot dummies                     left as {0, 1}

All transforms are fit on the whole column rather than the training split alone.
That is safe here because none of them look at a label — FoMo's preprocessing is
entirely unsupervised. The quantile *bins used for the text descriptions* are a
different matter and are fit on the training split only; see
``fomo/data/descriptions.py``.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import torch


# ── Core transforms ───────────────────────────────────────────────────────────

def impute_median(df: pd.DataFrame, cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Fill NaNs with the column median.

    LendingClub carries a number of columns that are entirely empty in any given
    slice (joint-application and hardship fields, mostly). Their median is
    undefined, so they are left alone here and dropped later by the >50%-NaN
    filter in ``prepare_lendingclub._feature_cols``. Skipping them explicitly
    also keeps pandas from emitting a "Mean of empty slice" warning per column.
    """
    df = df.copy()
    targets = cols if cols is not None else df.select_dtypes(include=[np.number]).columns.tolist()
    for c in targets:
        if c not in df.columns or df[c].notna().sum() == 0:
            continue
        df[c] = df[c].fillna(df[c].median())
    return df


def clip_outliers(df: pd.DataFrame, cols: List[str],
                  low: float = 0.01, high: float = 0.99) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            continue
        lo, hi = df[c].quantile(low), df[c].quantile(high)
        df[c] = df[c].clip(lo, hi)
    return df


def minmax_normalize(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            continue
        lo, hi = df[c].min(), df[c].max()
        df[c] = (df[c] - lo) / (hi - lo + 1e-8)
    return df


def quantile_normalize(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Map each column to uniform [0, 1] via empirical CDF (rank-based).

    Robust to any distribution shape — fat tails, spikes, zeros.
    Preferred over min-max for skewed financial amounts (income, bill balance).
    """
    from scipy.stats import rankdata
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            continue
        vals = df[c].values.astype(float)
        n = len(vals)
        ranks = rankdata(vals, method="average")
        df[c] = (ranks - 1) / (n - 1 + 1e-8)
    return df


def log1p_transform(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    log(1 + x) transform — compresses right-skewed distributions.

    Use before minmax/quantile for:
      - count features (late payments, credit lines)
      - large-range amounts when quantile is too slow
    """
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            continue
        df[c] = np.log1p(df[c].clip(lower=0))
    return df


# ── High-level per-type pipelines ─────────────────────────────────────────────

def preprocess_amounts(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Continuous skewed amounts (income, balances, bill amounts): log1p → quantile [0,1]."""
    df = impute_median(df, cols)
    df = clip_outliers(df, cols, low=0.0, high=0.99)
    df = log1p_transform(df, cols)
    df = quantile_normalize(df, cols)
    return df


def preprocess_counts(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Count features (late payments, credit lines, dependents): log1p → minmax [0,1]."""
    df = impute_median(df, cols)
    df = log1p_transform(df, cols)
    df = minmax_normalize(df, cols)
    return df


def preprocess_bounded(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Bounded continuous (age, rate, score): clip(p1, p99) → minmax [0,1]."""
    df = impute_median(df, cols)
    df = clip_outliers(df, cols, low=0.01, high=0.99)
    df = minmax_normalize(df, cols)
    return df


# ── Utilities ─────────────────────────────────────────────────────────────────


def threshold_label(series: pd.Series, q: float = 0.25,
                    direction: str = "below") -> np.ndarray:
    """Binary label: 1 if value is below/above the q-th quantile."""
    thresh = series.quantile(q if direction == "below" else 1 - q)
    if direction == "below":
        return (series < thresh).astype(int).values
    return (series > thresh).astype(int).values


