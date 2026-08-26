"""LendingClub training-description generation.

FoMo trains by contrastively aligning each row's feature vector with a
natural-language description of that row. Those descriptions are *derived from
features only* — they never see a label — which is what keeps the learned space
task-agnostic.

Two generators are provided:

``template``
    Deterministic, offline, no API key. Quantile-binned feature values are
    rendered into a fixed sentence frame (:func:`make_description` in
    ``prepare_lendingclub``). This is the repository default and it is what the
    paper's "Template" row of Table VII measures.

``llm``
    An OpenAI-compatible chat endpoint. The paper uses Qwen3-8B for training
    descriptions and GPT-4o for the ablation row. Point ``FOMO_LLM_BASE_URL`` at
    any server that speaks the OpenAI chat API (vLLM, Ollama, TGI, OpenAI
    itself) and set ``FOMO_LLM_MODEL``.

Only *binned, qualitative* signals are sent to the endpoint — "high DTI",
"exceptional FICO range" — never raw feature values. Bin edges come from the
training split only.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

# ── Endpoint configuration (environment only — never hard-code a key) ────────
LLM_BASE_URL = os.environ.get("FOMO_LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.environ.get("FOMO_LLM_API_KEY", "EMPTY")
LLM_MODEL = os.environ.get("FOMO_LLM_MODEL", "Qwen/Qwen3-8B")
LLM_TEMPERATURE = float(os.environ.get("FOMO_LLM_TEMPERATURE", "0.4"))

SECTION_KEYS = [
    "archetype", "loan_profile", "creditworthiness",
    "debt_load", "income_stability", "credit_history",
]

VALID_ARCHETYPES = frozenset([
    "prime low-risk borrower",
    "credit-stressed high-rate borrower",
    "debt-consolidating revolving spender",
    "income-stable conservative applicant",
    "thin-file emerging borrower",
    "high-utilization financially stretched borrower",
])

PROMPT = """
You are a behavioral data scientist generating highly distinctive borrower profile descriptions for CLIP-based contrastive learning.

Your output will be encoded into dense embeddings. The goal is maximum semantic separability — descriptions of different borrower archetypes must be lexically distinct so embeddings form clearly separated clusters.

You are given qualitative signals only. Do not invent numbers. Use ONLY qualitative terms — NEVER include raw numbers.

INPUT SIGNALS (from LendingClub loan application data):
* Archetype selection, Loan profile (amount, purpose, term)
* Creditworthiness (grade, sub-grade, FICO range)
* Debt load (DTI, open accounts, revolving utilization)
* Income stability (income level, employment length, home ownership)
* Credit history (delinquencies, credit inquiries, credit age)

ARCHETYPE SELECTION — select EXACTLY ONE:
* prime low-risk borrower
* credit-stressed high-rate borrower
* debt-consolidating revolving spender
* income-stable conservative applicant
* thin-file emerging borrower
* high-utilization financially stretched borrower

OUTPUT FORMAT — return exactly 6 labeled lines, nothing else:

1. Archetype: <one archetype label>
2. Loan Profile: <1 sentence — loan size, purpose, and term>
3. Creditworthiness: <1 sentence — grade tier and FICO range>
4. Debt Load: <1 sentence — DTI level, open accounts, revolving utilization>
5. Income Stability: <1 sentence — income level, employment tenure, housing situation>
6. Credit History: <1 sentence — delinquency pattern and recent credit inquiry activity>

RULES:
* Each section covers ONLY its assigned signals — no overlap.
* Use strong contrastive phrasing: "disciplined rather than impulsive", "stretched rather than comfortable".
* Avoid vague phrases: "tends to", "seems to", "likely".
* If ALL signals for a section are unknown, write exactly: "No information available."
* Return ONLY the 6 labeled lines. No explanation, no preamble.
"""


# ── Feature -> qualitative signal ────────────────────────────────────────────

def to_level(value, bins: list) -> str:
    """Map a numeric value to a qualitative label using (threshold, label) bins."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    for threshold, label in bins:
        if value < threshold:
            return label
    return bins[-1][1]


def make_quantile_bins(series, labels: list) -> list:
    """Data-driven (threshold, label) bins from a *training-split* series.

    Uses len(labels)-1 interior quantiles, evenly spaced in probability, after
    clipping at the 99th percentile to suppress outliers.
    """
    arr = pd.Series(series).dropna().values
    if len(arr) == 0 or len(labels) < 2:
        return [(float("inf"), labels[-1])]
    p99 = float(np.nanpercentile(arr, 99))
    arr = np.clip(arr, a_min=None, a_max=p99)
    n = len(labels)
    qs = np.nanquantile(arr, np.linspace(0, 1, n + 1)[1:-1])
    return [(float(q), lab) for q, lab in zip(qs, labels[:-1])] + [(float("inf"), labels[-1])]


def _parse_percent(val) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    if isinstance(val, str):
        return float(val.replace("%", "").strip())
    return float(val)


def _parse_term_months(val) -> int:
    if val is None:
        return 60
    if isinstance(val, str):
        digits = "".join(c for c in val if c.isdigit())
        return int(digits) if digits else 60
    return int(val)


def make_payload_fn(df_train: pd.DataFrame) -> Callable[[pd.Series], dict]:
    """Build row -> qualitative-signal-dict, with bins fit on the training split.

    ``int_rate`` is deliberately absent: it is the regression target and the
    source of two classification labels, so it must not leak into the text the
    encoder is aligned against.
    """
    revol_vals = df_train["revol_util"].apply(_parse_percent)
    stats = {
        "loan": make_quantile_bins(
            df_train["loan_amnt"],
            ["very small loan", "small loan", "moderate loan", "large loan", "very large loan"]),
        "dti": make_quantile_bins(
            df_train["dti"].dropna(),
            ["very low DTI", "low DTI", "moderate DTI", "high DTI", "very high DTI"]),
        "open": make_quantile_bins(
            df_train["open_acc"], ["few", "moderate", "many", "very many"]),
        "revol": make_quantile_bins(
            revol_vals.dropna(), ["very low", "low", "moderate", "high", "maxed out"]),
        "income": make_quantile_bins(
            df_train["annual_inc"],
            ["very low income", "low income", "moderate income", "high income", "very high income"]),
        "fico": make_quantile_bins(
            df_train["fico_range_low"].dropna(),
            ["poor", "fair", "good", "very good", "exceptional"]),
    }

    def _fn(row: pd.Series) -> dict:
        revol_util = _parse_percent(row.get("revol_util"))
        term_months = _parse_term_months(row.get("term"))
        return {
            "loan_profile": {
                "loan_amount": to_level(row.get("loan_amnt"), stats["loan"]),
                "loan_purpose": str(row.get("purpose", "unknown")).replace("_", " "),
                "term": "36-month" if term_months <= 36 else "60-month",
            },
            "creditworthiness": {
                "grade": str(row.get("grade", "unknown")),
                "sub_grade": str(row.get("sub_grade", "unknown")),
                "fico_range": to_level(row.get("fico_range_low"), stats["fico"]),
            },
            "debt_load": {
                "dti": to_level(row.get("dti"), stats["dti"]),
                "open_accounts": to_level(row.get("open_acc"), stats["open"]),
                "revol_utilization": to_level(revol_util, stats["revol"]),
            },
            "income_stability": {
                "annual_income": to_level(row.get("annual_inc"), stats["income"]),
                "employment_length": str(row.get("emp_length", "unknown")),
                "home_ownership": str(row.get("home_ownership", "unknown")).lower(),
            },
            "credit_history": {
                "delinq_2yrs": to_level(
                    row.get("delinq_2yrs"),
                    [(1, "none"), (2, "occasional"), (float("inf"), "frequent")]),
                "earliest_cr_line": str(row.get("earliest_cr_line", "unknown")),
                "inq_last_6mths": to_level(
                    row.get("inq_last_6mths"),
                    [(1, "none"), (3, "few"), (float("inf"), "many")]),
            },
        }

    return _fn


# ── Response parsing ─────────────────────────────────────────────────────────

NO_INFO_PHRASE = "no information available."

_UNKNOWN_PATTERNS = [
    re.compile(r"^unknown\b", re.IGNORECASE),
    re.compile(r"^[\w\s,/()\-]+\s+are\s+unknown\.$", re.IGNORECASE),
    re.compile(r"^[\w\s,/()\-]+\s+is\s+unknown\.$", re.IGNORECASE),
]


def _is_unknown_content(text: str) -> bool:
    return any(p.search(text) for p in _UNKNOWN_PATTERNS)


def _normalize_content(text: str) -> str:
    text = text[0].upper() + text[1:] if text else text
    if not text.endswith("."):
        text += "."
    return text


def parse_description(text: str) -> dict:
    """Parse the six labelled output lines into a section dict.

    Sections the model could not fill — and archetypes outside the allowed set —
    become ``None`` and are dropped when the sections are joined, rather than
    letting a hallucinated label into the training signal.
    """
    result = {k: None for k in SECTION_KEYS}
    for line in text.strip().splitlines():
        m = re.match(r"^\d+\.\s*(\w[\w\s]*):\s*(.+)$", line.strip())
        if not m:
            continue
        label = m.group(1).strip().lower().replace(" ", "_")
        content = m.group(2).strip()
        if label not in result:
            continue
        lowered = content.lower().rstrip(".")
        if lowered == NO_INFO_PHRASE.rstrip(".") or _is_unknown_content(content):
            result[label] = None
        elif label == "archetype" and lowered not in VALID_ARCHETYPES:
            result[label] = None
        else:
            result[label] = _normalize_content(content)
    return result


def sections_to_text(sections: dict) -> str:
    return " ".join(sections[k] for k in SECTION_KEYS if sections.get(k) is not None)


# ── LLM call ─────────────────────────────────────────────────────────────────

def call_llm(payload: dict, prompt: str = PROMPT, retries: int = 4) -> str:
    """One chat completion against an OpenAI-compatible endpoint."""
    from openai import OpenAI

    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=60.0)
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": str(payload)},
                ],
                stream=False,
                temperature=LLM_TEMPERATURE,
            )
            return response.choices[0].message.content
        except Exception as e:  # noqa: BLE001 — retried, then re-raised
            last_exc = e
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    raise last_exc  # type: ignore[misc]


class DescriptionGenerator:
    """Generate and cache one JSON file per row, so runs are resumable.

    Rows already on disk are skipped, which means an interrupted generation can
    simply be re-run. Failures are appended to ``errors.txt`` and leave no JSON,
    so a later run retries exactly those rows.
    """

    def __init__(self, output_dir: str | Path, num_workers: int = 16, prompt: str = PROMPT):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_workers = num_workers
        self.prompt = prompt
        self._error_lock = threading.Lock()
        self._error_log = self.output_dir / "errors.txt"

    def _process_row(self, uid: str, payload: dict) -> bool:
        out = self.output_dir / f"{uid}.json"
        if out.exists():
            return True
        try:
            sections = parse_description(call_llm(payload, self.prompt))
            out.write_text(json.dumps(sections, ensure_ascii=False), encoding="utf-8")
            return True
        except Exception as e:  # noqa: BLE001 — logged, row retried on next run
            with self._error_lock:
                with open(self._error_log, "a") as f:
                    f.write(f"{uid}\t{e}\n")
            return False

    def generate(self, df: pd.DataFrame, id_col: str, payload_fn, verbose: bool = True) -> None:
        rows = [(str(row[id_col]), row) for _, row in df.iterrows()]
        total, failed = len(rows), 0
        with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
            futures = {ex.submit(self._process_row, uid, payload_fn(row)): uid for uid, row in rows}
            for i, fut in enumerate(as_completed(futures), 1):
                if not fut.result():
                    failed += 1
                if verbose and (i % 1000 == 0 or i == total):
                    print(f"  [{i}/{total}]  failed={failed}", flush=True)
        print(f"  Generation complete — {total - failed}/{total} rows, {failed} failed.")

    def load(self, df: pd.DataFrame, id_col: str) -> list[str]:
        """Load cached descriptions aligned with ``df`` rows; "" where missing."""
        texts = []
        for _, row in df.iterrows():
            path = self.output_dir / f"{str(row[id_col])}.json"
            if path.exists():
                texts.append(sections_to_text(json.loads(path.read_text(encoding="utf-8"))))
            else:
                texts.append("")
        return texts
