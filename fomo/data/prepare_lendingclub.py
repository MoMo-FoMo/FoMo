"""
LendingClub preprocessing.

Three tasks share one feature matrix and one trained encoder:
  loan_default     loan_status (Charged Off = 1, Fully Paid = 0)
  high_int_rate    int_rate above the median
  int_rate_3class  int_rate tertile (low / mid / high)

plus interest-rate regression on the same held-out column.

``int_rate`` is held out of the feature matrix — it is the regression target and
the source of two of the three classification labels, so leaving it in would leak.
Rows are filtered to resolved loans (Fully Paid or Charged Off) so that a
ground-truth default label exists. Post-origination columns (recoveries, total
payments, last FICO, ...) are dropped for the same reason: they are only
recorded after the loan resolves.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import torch

from .utils import (
    impute_median, preprocess_amounts, preprocess_counts, preprocess_bounded,
    threshold_label,
)

HELD_OUT = "int_rate"
LABEL_COL = "loan_status"
RESOLVED_STATUSES = {"Fully Paid", "Charged Off"}

CATEGORICAL_COLS = [
    "term", "grade", "sub_grade", "emp_length",
    "home_ownership", "verification_status", "purpose",
    "application_type",
]


DROP_COLS = ["addr_state", "id", "member_id", "url", "desc", "title",
             "zip_code", "issue_d", "earliest_cr_line"]

# Post-origination outcome columns — recorded after loan resolves, not available at origination
POST_ORIG_COLS = [
    "out_prncp", "out_prncp_inv",
    "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee",
    "last_pymnt_amnt", "last_fico_range_high", "last_fico_range_low",
    "chargeoff_within_12_mths",
    "hardship_amount", "hardship_dpd", "hardship_last_payment_amount",
    "hardship_length", "hardship_payoff_balance_amount",
    "deferral_term", "orig_projected_additional_accrued_interest",
    "settlement_amount", "settlement_percentage", "settlement_term",
    "delinq_amnt",
]

# Large dollar amounts — use log1p + minmax normalization
AMOUNT_COLS = [
    "loan_amnt", "funded_amnt", "funded_amnt_inv", "annual_inc",
    "annual_inc_joint", "installment", "revol_bal",
    "avg_cur_bal", "bc_open_to_buy", "max_bal_bc",
    "tot_cur_bal", "tot_hi_cred_lim", "total_bal_ex_mort",
    "total_bal_il", "total_bc_limit", "total_il_high_credit_limit",
    "total_rev_hi_lim", "tot_coll_amt",
]

# Count-like columns — natural zero is meaningful; use log1p + minmax
COUNT_COLS = [
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "total_acc",
    "acc_open_past_24mths", "inq_fi", "inq_last_12m", "mort_acc",
    "num_accts_ever_120_pd", "num_actv_bc_tl", "num_actv_rev_tl",
    "num_bc_sats", "num_bc_tl", "num_il_tl", "num_op_rev_tl",
    "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats",
    "num_tl_120dpd_2m", "num_tl_30dpd", "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m", "open_acc_6m", "open_act_il",
    "open_il_12m", "open_il_24m", "open_rv_12m", "open_rv_24m",
    "pub_rec_bankruptcies", "tax_liens", "total_cu_tl",
    "acc_now_delinq", "collections_12_mths_ex_med",
]


def _clean_percent(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        return series.str.replace("%", "", regex=False).astype(float)
    return series.astype(float)


def _clean_term(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        return series.str.extract(r"(\d+)").astype(float)
    return series.astype(float)


def load_lendingclub(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)

    # Filter to resolved loans only (ground-truth default label available)
    if LABEL_COL in df.columns:
        df = df[df[LABEL_COL].isin(RESOLVED_STATUSES)].copy()
        df["_loan_status_bin"] = (df[LABEL_COL] == "Charged Off").astype(int)
        df = df.drop(columns=[LABEL_COL])

    # Drop identifier, leakage, and post-origination outcome cols
    drop_all = DROP_COLS + POST_ORIG_COLS
    df = df.drop(columns=[c for c in drop_all if c in df.columns], errors="ignore")

    if HELD_OUT in df.columns:
        df[HELD_OUT] = _clean_percent(df[HELD_OUT])
    if "revol_util" in df.columns:
        df["revol_util"] = _clean_percent(df["revol_util"])
    if "term" in df.columns:
        df["term"] = _clean_term(df["term"])

    # One-hot encode categoricals
    cats = [c for c in CATEGORICAL_COLS if c in df.columns and c != "addr_state"]
    df = pd.get_dummies(df, columns=cats, drop_first=True)

    # Large skewed dollar amounts → log1p + minmax
    _amounts = [c for c in AMOUNT_COLS if c in df.columns]
    df = preprocess_amounts(df, _amounts)

    # Held-out int_rate → bounded [0,1]
    if HELD_OUT in df.columns:
        df = preprocess_bounded(df, [HELD_OUT])

    # Count-like columns → log1p + minmax
    _counts = [c for c in COUNT_COLS if c in df.columns]
    df = preprocess_counts(df, _counts)

    # Bounded continuous (ratios, rates, percentages, months-since)
    _bounded = [c for c in ["dti", "dti_joint", "revol_util", "term",
                             "bc_util", "all_util", "il_util",
                             "pct_tl_nvr_dlq", "percent_bc_gt_75",
                             "fico_range_low", "fico_range_high"] if c in df.columns]
    df = preprocess_bounded(df, _bounded)

    # Catch-all: normalize any remaining numeric columns not yet handled
    _handled = set(_amounts + [HELD_OUT] + _counts + _bounded)
    _leftover = [c for c in df.select_dtypes(include=[np.number]).columns
                 if c not in _handled and c not in {"_loan_status_bin"}]
    df = impute_median(df, cols=_leftover)
    df = preprocess_bounded(df, _leftover)

    # Final impute for any remaining NaNs
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = impute_median(df, cols=num_cols)

    return df


def _feature_cols(df: pd.DataFrame) -> List[str]:
    num = df.select_dtypes(include="number")
    exclude = {HELD_OUT, "_loan_status_bin", "_lc_orig_idx"}
    return [c for c in num.columns if c not in exclude and num[c].isna().mean() <= 0.5]


def get_features(df: pd.DataFrame) -> torch.Tensor:
    cols = _feature_cols(df)
    sub = df[cols].copy().fillna(df[cols].median())
    return torch.tensor(sub.astype(float).values, dtype=torch.float32)


def get_labels(df: pd.DataFrame) -> dict:
    rate = df[HELD_OUT]
    q33, q67 = rate.quantile(1/3), rate.quantile(2/3)
    int_rate_3class = np.where(rate <= q33, 0, np.where(rate <= q67, 1, 2)).astype(int)
    return {
        "loan_default":    df["_loan_status_bin"].values.astype(int),
        "high_int_rate":   threshold_label(df[HELD_OUT], q=0.5, direction="above"),
        "int_rate_3class": int_rate_3class,
    }


def get_regression_target(df: pd.DataFrame) -> np.ndarray:
    return df[HELD_OUT].values.astype(float)


def _to_level(value, bins):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    for threshold, label in bins:
        if value < threshold:
            return label
    return bins[-1][1]


def make_description(row: pd.Series) -> str:
    """Rich multi-sentence template covering grade, FICO, loan profile,
    income/employment, debt metrics, and credit history.
    All continuous inputs are normalized [0,1] after preprocessing.
    """
    # ── Grade (A is reference — no column present) ────────────────────────────
    grade = "A"
    for g in ["B", "C", "D", "E", "F", "G"]:
        if row.get(f"grade_{g}", 0) > 0.5:
            grade = g
            break
    grade_desc = {
        "A": "prime", "B": "near-prime", "C": "mid-tier",
        "D": "below-average", "E": "subprime",
        "F": "high-risk", "G": "very high-risk",
    }[grade]

    # ── FICO score (normalized [0,1]; distribution skewed low: p50≈0.19) ──────
    fico = row.get("fico_range_low", 0.2)
    fico_desc = _to_level(fico, [
        (0.05, "poor"), (0.15, "fair"), (0.35, "good"),
        (0.60, "very good"), (float("inf"), "exceptional"),
    ])

    # ── Loan size & term ──────────────────────────────────────────────────────
    loan = row.get("loan_amnt", 0.3)
    loan_desc = _to_level(loan, [
        (0.20, "very small"), (0.40, "small"),
        (0.60, "moderate"), (0.80, "large"), (float("inf"), "very large"),
    ])
    term_desc = "60-month" if row.get("term_60", 0) > 0.5 else "36-month"

    # ── Loan purpose (car / wedding / educational are reference or absent) ────
    purpose = "general"
    for p, label in [
        ("debt_consolidation",  "debt consolidation"),
        ("credit_card",         "credit card refinancing"),
        ("home_improvement",    "home improvement"),
        ("small_business",      "small business"),
        ("major_purchase",      "major purchase"),
        ("medical",             "medical expenses"),
        ("house",               "house purchase"),
        ("moving",              "moving expenses"),
        ("vacation",            "vacation"),
        ("renewable_energy",    "renewable energy"),
        ("other",               "other purposes"),
    ]:
        if row.get(f"purpose_{p}", 0) > 0.5:
            purpose = label
            break

    # ── Annual income (normalized [0,1]; roughly uniform) ────────────────────
    inc = row.get("annual_inc", 0.3)
    inc_desc = _to_level(inc, [
        (0.20, "very low"), (0.40, "low"),
        (0.60, "moderate"), (0.80, "high"), (float("inf"), "very high"),
    ])

    # ── Home ownership ────────────────────────────────────────────────────────
    if row.get("home_ownership_MORTGAGE", 0) > 0.5:
        home_desc = "with a mortgage"
    elif row.get("home_ownership_OWN", 0) > 0.5:
        home_desc = "who owns their home outright"
    elif row.get("home_ownership_RENT", 0) > 0.5:
        home_desc = "who rents"
    else:
        home_desc = "with other housing"

    # ── Employment length (1 year is reference — no column present) ───────────
    emp_desc = "1 year of employment"  # reference category
    for col, label in [
        ("emp_length_10+ years", "10+ years of employment"),
        ("emp_length_9 years",   "9 years of employment"),
        ("emp_length_8 years",   "8 years of employment"),
        ("emp_length_7 years",   "7 years of employment"),
        ("emp_length_6 years",   "6 years of employment"),
        ("emp_length_5 years",   "5 years of employment"),
        ("emp_length_4 years",   "4 years of employment"),
        ("emp_length_3 years",   "3 years of employment"),
        ("emp_length_2 years",   "2 years of employment"),
        ("emp_length_< 1 year",  "less than 1 year of employment"),
    ]:
        if row.get(col, 0) > 0.5:
            emp_desc = label
            break

    # ── Debt metrics (normalized [0,1]) ───────────────────────────────────────
    dti = row.get("dti", 0.45)
    dti_desc = _to_level(dti, [
        (0.20, "very low"), (0.35, "low"),
        (0.50, "moderate"), (0.70, "high"), (float("inf"), "very high"),
    ])

    revol = row.get("revol_util", 0.5)
    revol_desc = _to_level(revol, [
        (0.20, "very low"), (0.40, "low"),
        (0.60, "moderate"), (0.80, "high"), (float("inf"), "maxed-out"),
    ])

    # open_acc is tightly clustered: p25=0.40, p50=0.48, p75=0.56
    open_acc = row.get("open_acc", 0.48)
    open_desc = _to_level(open_acc, [
        (0.40, "few"), (0.50, "moderate"),
        (0.60, "many"), (float("inf"), "very many"),
    ])

    # ── Credit history (highly right-skewed: p75=0 for delinq, p50=0 for inq) ─
    delinq = row.get("delinq_2yrs", 0.0)
    delinq_desc = _to_level(delinq, [
        (0.01, "no recent delinquencies"),
        (0.15, "occasional delinquencies"),
        (float("inf"), "frequent delinquencies"),
    ])

    inq = row.get("inq_last_6mths", 0.0)
    inq_desc = _to_level(inq, [
        (0.01, "no recent credit inquiries"),
        (0.40, "a few recent credit inquiries"),
        (float("inf"), "multiple recent credit inquiries"),
    ])

    return (
        f"A {grade_desc} (grade {grade}) borrower with {fico_desc} credit score "
        f"seeking a {loan_desc} {term_desc} {purpose} loan. "
        f"{inc_desc.capitalize()} income, {home_desc}, with {emp_desc}. "
        f"Debt-to-income ratio is {dti_desc}, revolving utilization {revol_desc}, "
        f"and {open_desc} open credit accounts. "
        f"Credit history shows {delinq_desc} and {inq_desc}."
    )


def prepare_lendingclub(csv_path: str) -> dict:
    """Load and preprocess the LendingClub sample.

    Returns a dict with:
      features          (N, 75) float32 tensor of normalised features (encoder input)
      descriptions      list[str] template descriptions, one per row
      labels            dict of the three classification tasks
      regression_target (N,) int_rate normalised to [0, 1]

    LLM-generated training descriptions are produced separately by
    ``scripts/generate_descriptions.py`` and loaded from a cache file; they
    replace ``descriptions`` for training-split rows only.
    """
    df = load_lendingclub(csv_path)
    feature_cols = _feature_cols(df)
    return {
        "df": df,
        "features": get_features(df),
        "descriptions": [make_description(row) for _, row in df.iterrows()],
        "labels": get_labels(df),
        "regression_target": get_regression_target(df),
        "feature_cols": feature_cols,
        "held_out": HELD_OUT,
    }
