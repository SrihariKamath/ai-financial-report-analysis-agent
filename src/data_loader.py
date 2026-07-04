"""Data loading and validation utilities."""

from pathlib import Path

import pandas as pd


REQUIRED_REPORT_COLUMNS = {
    "report_id",
    "company",
    "ticker",
    "sector",
    "fiscal_year",
    "revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "total_assets",
    "total_liabilities",
    "cash_flow_operations",
    "risk_factors",
    "management_summary",
    "report_text",
}

REQUIRED_STOCK_COLUMNS = {
    "ticker",
    "company",
    "current_price",
    "market_cap",
    "pe_ratio",
    "eps",
    "dividend_yield",
    "52_week_high",
    "52_week_low",
    "analyst_sentiment",
    "volatility_level",
}


def load_financial_reports(path: str | Path) -> pd.DataFrame:
    """Load synthetic financial report records from a CSV file."""
    df = pd.read_csv(path)
    validate_financial_reports(df)
    return df


def load_stock_metrics(path: str | Path) -> pd.DataFrame:
    """Load synthetic stock metric records from a CSV file."""
    df = pd.read_csv(path)
    missing = REQUIRED_STOCK_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Stock metrics file is missing required columns: {sorted(missing)}")
    return df


def validate_financial_reports(df: pd.DataFrame) -> None:
    """Validate that the financial report DataFrame contains the required schema."""
    missing = REQUIRED_REPORT_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Financial reports file is missing required columns: {sorted(missing)}")
    if df["report_text"].isna().any():
        raise ValueError("Financial reports file contains missing report_text values.")


def create_report_corpus(df: pd.DataFrame) -> list[str]:
    """Create clean report text chunks for embedding and retrieval."""
    validate_financial_reports(df)
    return (
        df["report_text"]
        .fillna("")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .tolist()
    )
