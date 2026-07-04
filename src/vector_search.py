"""Hybrid exact-match and semantic search over synthetic financial reports."""

import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


RESULT_COLUMNS = [
    "report_id",
    "company",
    "ticker",
    "sector",
    "fiscal_year",
    "revenue",
    "net_income",
    "risk_factors",
    "management_summary",
    "similarity_score",
]

OPTIONAL_RESULT_COLUMNS = ["profit_margin", "gross_margin", "debt_to_assets", "cash_flow_margin"]


def _result_columns(df: pd.DataFrame) -> list[str]:
    """Return required result columns plus optional ratio columns when present."""
    return RESULT_COLUMNS + [column for column in OPTIONAL_RESULT_COLUMNS if column in df.columns]


def extract_ticker_or_company(query: str, df: pd.DataFrame) -> dict:
    """Extract an exact ticker or company name match from a user query."""
    query_text = query.lower()
    query_tokens = set(re.findall(r"\b[A-Za-z]{2,6}\b", query.upper()))

    for ticker in df["ticker"].dropna().astype(str).str.upper().unique():
        if ticker in query_tokens:
            return {"match_type": "ticker", "value": ticker}

    for company in df["company"].dropna().astype(str).unique():
        if company.lower() in query_text:
            return {"match_type": "company", "value": company}

    return {"match_type": None, "value": None}


def search_reports(
    query: str,
    model,
    embeddings: np.ndarray,
    df: pd.DataFrame,
    top_k: int = 3,
) -> pd.DataFrame:
    """Search report records, prioritizing exact company or ticker matches before semantic retrieval."""
    match = extract_ticker_or_company(query, df)
    top_k = max(1, int(top_k))

    if match["match_type"] == "ticker":
        matched = df[df["ticker"].str.upper() == match["value"]].copy()
        matched["similarity_score"] = 1.0
        return matched.sort_values("fiscal_year", ascending=False).head(top_k)[_result_columns(matched)]

    if match["match_type"] == "company":
        matched = df[df["company"].str.lower() == str(match["value"]).lower()].copy()
        matched["similarity_score"] = 1.0
        return matched.sort_values("fiscal_year", ascending=False).head(top_k)[_result_columns(matched)]

    if embeddings.size == 0:
        raise ValueError("Embeddings are empty. Generate report embeddings before search.")

    query_embedding = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores = cosine_similarity(query_embedding, embeddings)[0]
    result_df = df.copy()
    result_df["similarity_score"] = scores
    return result_df.sort_values("similarity_score", ascending=False).head(top_k)[_result_columns(result_df)]
