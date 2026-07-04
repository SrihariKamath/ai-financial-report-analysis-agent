"""Reusable agent tools for financial report analysis workflows."""

import pandas as pd

from src.financial_metrics import (
    add_financial_ratios,
    compare_companies,
    identify_financial_risks,
    rank_by_profitability,
)
from src.report_generator import DISCLAIMER


def get_company_report(company_or_ticker: str, df: pd.DataFrame) -> pd.DataFrame:
    """Return report rows for a company name or ticker."""
    key = company_or_ticker.lower()
    mask = df["company"].str.lower().eq(key) | df["ticker"].str.lower().eq(key)
    return df.loc[mask].sort_values("fiscal_year", ascending=False)


def compare_two_companies(company_a: str, company_b: str, df: pd.DataFrame) -> pd.DataFrame:
    """Compare two companies or tickers across financial metrics."""
    return compare_companies(df, [company_a, company_b])


def get_top_profitability_companies(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Return the top companies by net profit margin."""
    return rank_by_profitability(df).head(n)


def get_high_risk_companies(df: pd.DataFrame) -> pd.DataFrame:
    """Return companies with risk flags based on leverage, losses, cash flow, or keywords."""
    return identify_financial_risks(df)


def summarize_sector_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize average revenue, profitability, and leverage by sector."""
    enriched = add_financial_ratios(df) if "profit_margin" not in df.columns else df.copy()
    return (
        enriched.groupby("sector", as_index=False)
        .agg(
            revenue=("revenue", "mean"),
            net_income=("net_income", "mean"),
            profit_margin=("profit_margin", "mean"),
            gross_margin=("gross_margin", "mean"),
            debt_to_assets=("debt_to_assets", "mean"),
        )
        .sort_values("profit_margin", ascending=False)
    )


def generate_analyst_brief(company_or_ticker: str, reports_df: pd.DataFrame, stock_df: pd.DataFrame) -> str:
    """Generate a concise analyst-style brief without investment advice."""
    reports = get_company_report(company_or_ticker, reports_df)
    if reports.empty:
        return f"No synthetic report was found for {company_or_ticker}. {DISCLAIMER}"

    enriched = add_financial_ratios(reports)
    latest = enriched.iloc[0]
    stock_match = stock_df[stock_df["ticker"].str.upper() == str(latest["ticker"]).upper()]
    stock_text = ""
    if not stock_match.empty:
        stock = stock_match.iloc[0]
        stock_text = (
            f"\n- Synthetic stock metrics: price ${stock['current_price']:.2f}, "
            f"P/E {stock['pe_ratio']:.1f}, sentiment {stock['analyst_sentiment']}, "
            f"and {stock['volatility_level']} volatility."
        )

    return (
        f"{latest['company']} ({latest['ticker']}) fiscal {int(latest['fiscal_year'])} analyst brief:\n"
        f"- Revenue: ${latest['revenue']:,.1f}B\n"
        f"- Net income: ${latest['net_income']:,.1f}B\n"
        f"- Profit margin: {latest['profit_margin'] * 100:.1f}%\n"
        f"- Gross margin: {latest['gross_margin'] * 100:.1f}%\n"
        f"- Debt-to-assets: {latest['debt_to_assets'] * 100:.1f}%\n"
        f"- Key risks: {latest['risk_factors']}\n"
        f"- Management summary: {latest['management_summary']}{stock_text}\n\n"
        f"{DISCLAIMER}"
    )
