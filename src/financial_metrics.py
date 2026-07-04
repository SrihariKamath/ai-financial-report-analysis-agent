"""Financial ratio calculations, rankings, comparisons, and risk detection."""

import pandas as pd


RISK_KEYWORDS = [
    "regulation",
    "supply chain",
    "litigation",
    "demand slowdown",
    "cybersecurity",
    "interest rates",
]


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return a safe division result with zero for missing or zero denominators."""
    if pd.isna(denominator) or denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def calculate_profit_margin(row: pd.Series) -> float:
    """Calculate net income divided by revenue."""
    return _safe_divide(row.get("net_income", 0), row.get("revenue", 0))


def calculate_gross_margin(row: pd.Series) -> float:
    """Calculate gross profit divided by revenue."""
    return _safe_divide(row.get("gross_profit", 0), row.get("revenue", 0))


def calculate_debt_to_assets(row: pd.Series) -> float:
    """Calculate total liabilities divided by total assets."""
    return _safe_divide(row.get("total_liabilities", 0), row.get("total_assets", 0))


def calculate_cash_flow_margin(row: pd.Series) -> float:
    """Calculate operating cash flow divided by revenue."""
    return _safe_divide(row.get("cash_flow_operations", 0), row.get("revenue", 0))


def add_financial_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the DataFrame with core financial ratio columns added."""
    enriched = df.copy()
    enriched["profit_margin"] = enriched.apply(calculate_profit_margin, axis=1)
    enriched["gross_margin"] = enriched.apply(calculate_gross_margin, axis=1)
    enriched["debt_to_assets"] = enriched.apply(calculate_debt_to_assets, axis=1)
    enriched["cash_flow_margin"] = enriched.apply(calculate_cash_flow_margin, axis=1)
    return enriched


def compare_companies(df: pd.DataFrame, companies_or_tickers: list[str]) -> pd.DataFrame:
    """Compare selected companies or tickers using financial metrics and ratios."""
    enriched = add_financial_ratios(df) if "profit_margin" not in df.columns else df.copy()
    keys = {item.lower() for item in companies_or_tickers}
    mask = enriched["company"].str.lower().isin(keys) | enriched["ticker"].str.lower().isin(keys)
    columns = [
        "company",
        "ticker",
        "fiscal_year",
        "revenue",
        "net_income",
        "profit_margin",
        "gross_margin",
        "debt_to_assets",
        "cash_flow_margin",
    ]
    return enriched.loc[mask, columns].sort_values(["company", "fiscal_year"], ascending=[True, False])


def rank_by_profitability(df: pd.DataFrame) -> pd.DataFrame:
    """Rank companies by net profit margin."""
    enriched = add_financial_ratios(df) if "profit_margin" not in df.columns else df.copy()
    return enriched.sort_values("profit_margin", ascending=False)


def rank_by_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Rank companies by revenue."""
    return df.sort_values("revenue", ascending=False)


def identify_financial_risks(df: pd.DataFrame) -> pd.DataFrame:
    """Flag companies with leverage, loss, cash flow, or risk keyword concerns."""
    enriched = add_financial_ratios(df) if "profit_margin" not in df.columns else df.copy()

    def flags(row: pd.Series) -> list[str]:
        found = []
        risk_text = str(row.get("risk_factors", "")).lower()
        if row.get("debt_to_assets", 0) > 0.65:
            found.append("high debt-to-assets")
        if row.get("net_income", 0) < 0:
            found.append("negative net income")
        if row.get("cash_flow_operations", 0) <= 0 or row.get("cash_flow_margin", 0) < 0.05:
            found.append("weak operating cash flow")
        for keyword in RISK_KEYWORDS:
            if keyword in risk_text:
                found.append(keyword)
        return sorted(set(found))

    risk_df = enriched.copy()
    risk_df["risk_flags"] = risk_df.apply(flags, axis=1)
    return risk_df[risk_df["risk_flags"].str.len() > 0].sort_values(
        ["fiscal_year", "company"], ascending=[False, True]
    )
