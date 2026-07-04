"""Rule-based evaluator for generated financial report answers."""

import re

import pandas as pd


def _score_has_terms(answer: str, terms: list[str], threshold: int) -> int:
    """Score answer coverage based on matched terms."""
    hits = sum(1 for term in terms if term.lower() in answer.lower())
    if hits >= threshold:
        return 5
    if hits >= max(1, threshold - 1):
        return 4
    if hits > 0:
        return 3
    return 2


def evaluate_generated_report(query: str, answer: str, context_df: pd.DataFrame) -> dict:
    """Evaluate a generated answer with a lightweight LLM-as-a-judge style rubric."""
    answer_text = answer.lower()
    companies = context_df["company"].dropna().astype(str).tolist() if "company" in context_df else []
    tickers = context_df["ticker"].dropna().astype(str).tolist() if "ticker" in context_df else []

    relevance_terms = [*companies, *tickers, *re.findall(r"\b\w{4,}\b", query)]
    relevance = _score_has_terms(answer, relevance_terms, 2)

    financial_terms = ["revenue", "net income", "margin", "$", "fiscal"]
    financial_grounding = _score_has_terms(answer, financial_terms, 3)

    risk_coverage = 5 if "risk" in answer_text and any(
        str(risk).lower() in answer_text for risk in context_df.get("risk_factors", pd.Series(dtype=str)).tolist()
    ) else 3 if "risk" in answer_text else 2

    clarity = 5 if len(answer.split()) >= 60 and "- " in answer else 4 if len(answer.split()) >= 35 else 3
    completeness = 5 if "not financial advice" in answer_text and "management summary" in answer_text else 4

    scores = {
        "relevance": int(relevance),
        "financial_grounding": int(financial_grounding),
        "risk_coverage": int(risk_coverage),
        "clarity": int(clarity),
        "completeness": int(completeness),
    }
    overall = round(sum(scores.values()) / len(scores), 2)
    feedback = (
        "The answer is grounded in retrieved synthetic report context and includes the required disclaimer."
        if overall >= 4
        else "The answer may need stronger company-specific financial details or risk coverage."
    )
    return {**scores, "overall_score": overall, "feedback": feedback}
