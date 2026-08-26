"""Language probes for the LendingClub tasks.

A probe is the *task definition*, written in natural language. Swapping the
probe is the only thing that changes between the three classification tasks and
the regression task below — the encoder, the embeddings and the weights are
identical across all of them. That is the claim the LendingClub showcase is
making, so these strings are as much a part of the method as the model code.

For classification, ``PROBES[task][c]`` describes class ``c``; index 0 is the
negative class. For regression, index 0 is the low anchor and index 1 the high
anchor.

The default probes were written by GPT-4o and are the "GPT-4o" row of Table VI.
``PROBES_BRIEF`` is the "Brief keyword" row. ``PROBES_NEGATION`` is a diagnostic
that swaps polarity — it is not in the camera-ready table but shows the score
inverting, which is the sanity check that the space really is oriented by the
probe text rather than by anything memorised at training time.
"""

from __future__ import annotations

PROBES: dict[str, list[str]] = {

    "loan_default": [
        "Prime low-risk borrower. Exceptional FICO range, grade A or B. Low DTI. "
        "Low revolving utilization. High income, long employment. Mortgage or own. "
        "No delinquencies in two years. No recent credit inquiries. "
        "Short-term 36-month loan for home improvement, car, or major purchase.",
        "High-utilization financially stretched borrower. Poor FICO range, grade D or E. "
        "Very high DTI. High revolving utilization. Low income. Short employment. "
        "Renting. Frequent delinquencies in two years. Multiple recent inquiries. "
        "Long-term 60-month loan for debt consolidation or credit card.",
    ],

    "high_int_rate": [
        "A prime low-risk borrower with exceptional FICO range, grade A or B "
        "creditworthiness, very low DTI, low revolving utilization, and high income "
        "stability, qualifying for the lowest interest rate tier.",
        "A credit-stressed high-rate borrower with a poor or fair FICO range, grade "
        "D or E sub-grade, very high DTI, high revolving utilization, and frequent "
        "recent credit inquiries, assigned to a high interest rate tier.",
    ],

    "int_rate_3class": [
        # Class 0 — low rate (bottom tertile, ~<11%)
        "A prime low-risk borrower with an exceptional FICO range, grade A or B "
        "creditworthiness, very low DTI, low revolving utilization, high annual income, "
        "long employment tenure, and no delinquencies, qualifying for the lowest "
        "interest rate tier.",
        # Class 1 — middle rate (middle tertile, ~11-17%)
        "A moderate-risk borrower with a fair-to-good FICO range, grade B or C "
        "creditworthiness, moderate DTI, moderate revolving utilization, and stable "
        "employment, qualifying for a mid-range interest rate.",
        # Class 2 — high rate (top tertile, ~>17%)
        "A credit-stressed high-rate borrower with a poor or fair FICO range, grade D "
        "or E creditworthiness, very high DTI, high revolving utilization, low income, "
        "and frequent delinquencies, assigned to the highest interest rate tier.",
    ],

    # Regression anchors: [low, high]. These reuse the high_int_rate wording,
    # which was tuned to separate the interest-rate axis and carries richer
    # vocabulary than a bare "low rate" / "high rate" pair would.
    "int_rate": [
        "A prime low-risk borrower with exceptional FICO range, grade A or B "
        "creditworthiness, very low DTI, low revolving utilization, and high income "
        "stability, qualifying for the lowest interest rate tier.",
        "A credit-stressed high-rate borrower with a poor or fair FICO range, grade "
        "D or E sub-grade, very high DTI, high revolving utilization, and frequent "
        "recent credit inquiries, assigned to a high interest rate tier.",
    ],
}

CLASSIFICATION_TASKS = ["loan_default", "high_int_rate", "int_rate_3class"]
REGRESSION_TASK = "int_rate"

# Which class index counts as "positive" when reducing a binary probe to a score.
TARGET_CLASS = {"loan_default": 1, "high_int_rate": 1}


def get_probe(task: str) -> list[str]:
    if task not in PROBES:
        raise ValueError(f"unknown task {task!r}; choose from {sorted(PROBES)}")
    return PROBES[task]


# ── Table VI: probe-phrasing ablation ────────────────────────────────────────

PROBES_BRIEF: dict[str, list[str]] = {
    "loan_default": [
        "prime borrower, grade A, low DTI, high FICO, fully paid",
        "subprime borrower, grade D-E, high DTI, low FICO, charged off",
    ],
    "high_int_rate": [
        "prime borrower, grade A, low DTI, high FICO",
        "subprime borrower, grade D-E, high DTI, low FICO",
    ],
    "int_rate": [
        "low interest rate, prime borrower, grade A, low DTI, high FICO",
        "high interest rate, subprime borrower, grade D-E, high DTI, low FICO",
    ],
}

# Polarity-swapped diagnostic: the ranking should invert, not degrade to chance.
PROBES_NEGATION: dict[str, list[str]] = {
    "loan_default": [
        "A creditworthy low-risk borrower who fully repaid the loan — grade A or B, "
        "high FICO, low DTI, stable income, no recent delinquencies.",
        "A financially distressed borrower who charged off the loan — grade D or E, "
        "poor FICO, very high DTI, low income, multiple delinquencies and inquiries.",
    ],
    "high_int_rate": [
        "A prime creditworthy borrower qualifying for the lowest rate tier — "
        "excellent FICO, grade A or B, minimal debt burden.",
        "A financially stretched borrower assigned a high interest rate — "
        "poor FICO, grade D or E, heavy debt load and recent inquiries.",
    ],
    "int_rate": [
        "A credit-stressed high-rate borrower with poor FICO, grade D or E, "
        "very high DTI, high revolving utilization, assigned a high interest rate.",
        "A prime low-risk borrower with exceptional FICO, grade A or B, "
        "very low DTI, low revolving utilization, qualifying for the lowest rate.",
    ],
}

# The GPT-4o row of Table VI is the default PROBES above.
PROBES_GPT4O = {k: PROBES[k] for k in ("loan_default", "high_int_rate", "int_rate")}


# ── Prompts used to generate probes with an LLM ──────────────────────────────
# Reproducing the "Qwen3-8B" row of Table VI means re-running these against a
# Qwen3-8B endpoint; the generation is sampled, so it will not land on exactly
# the published numbers. See scripts/ablation_probe.py.

PROBE_PROMPT_CLASSIFICATION = """\
You are a financial data expert. Generate two text descriptions for a tabular \
machine learning task: {task_desc}

Here are example borrower descriptions from this dataset (showing the vocabulary \
and granularity used to characterize individual borrowers):
{examples_block}

Write one description for the NEGATIVE class (label=0) and one for the POSITIVE \
class (label=1). Each description should be 2-4 sentences, precise, and use the \
same feature vocabulary as the examples above. The descriptions will be used as \
semantic probes for zero-shot classification.
"""

PROBE_TASK_DESCRIPTIONS = {
    "loan_default": (
        "binary classification of LendingClub loan applicants: did they default "
        "(Charged Off=1) or fully repay (Fully Paid=0)? Features include FICO score "
        "range, loan grade, DTI ratio, revolving utilization, annual income, employment "
        "length, home ownership, delinquency history, number of recent credit inquiries, "
        "loan purpose, and loan term (36 or 60 months)."
    ),
    "high_int_rate": (
        "binary classification of LendingClub loan applicants: is their assigned "
        "interest rate above the median (high rate)? Features include FICO score range, "
        "loan grade, DTI ratio, revolving utilization, annual income, employment length, "
        "delinquency history, and number of recent credit inquiries."
    ),
}

PROBE_PROMPT_REGRESSION = """\
You are a financial data expert. Write exactly two anchor descriptions for a \
zero-shot RANKING model that predicts continuous LendingClub interest rates \
(range 5.32%-28.99%) using:

  rank_score(borrower) = cos(borrower_emb, HIGH_anchor) - cos(borrower_emb, LOW_anchor)

VOCABULARY — use these exact phrases, no alternatives
  Grade:           A1, A2, B, C, D, E, F, G5  (A1 = lowest rate, G5 = highest)
  FICO range:      exceptional / very good / good / fair / poor
  DTI:             very low / low / moderate / high / very high
  Revolving util.: no / very low / low / moderate / high / very high
  Delinquencies:   no / occasional / frequent
  Inquiries:       no / few / many  (last 6 months)
  Employment:      10+ years / 7 years / 3 years / 1 year / less than 1 year
  Ownership:       mortgage / own / rent

FORMAT — write in this exact style (one dense sentence per anchor)
"A [prime/credit-stressed] [low-risk/high-rate] borrower with [FICO] FICO range, \
[grade] creditworthiness, [DTI] DTI, [utilization] revolving utilization, \
[income] income, [employment] of employment, [ownership], \
[delinquency] delinquencies in two years, and [inquiry] recent credit inquiries, \
[qualifying for / assigned to] the [lowest/highest] interest rate tier."

WRITE
LOW_ANCHOR  — 5.32% rate (absolute minimum):
  Use: A1 creditworthiness, exceptional FICO range, very low DTI, very low \
revolving utilization, high income, 10+ years of employment, mortgage, no \
delinquencies in two years, no recent credit inquiries.

HIGH_ANCHOR — 28.99% rate (absolute maximum):
  Use: G5 creditworthiness, poor FICO range, very high DTI, very high \
revolving utilization, low income, less than 1 year of employment, renting, \
frequent delinquencies in two years, many recent credit inquiries.

Do NOT mention loan amount, loan term, or loan purpose — they do not determine \
interest rate tier assignment.
"""
