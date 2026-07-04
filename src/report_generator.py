"""Rule-based RAG-style financial answer generation."""

import pandas as pd


DISCLAIMER = (
    "No buy, sell, or hold recommendation is provided. "
    "This is a synthetic demo analysis and not financial advice."
)


def _format_money(value: float) -> str:
    """Format a numeric value in billions for display."""
    return f"${value:,.1f}B"


def _format_pct(value: float) -> str:
    """Format a decimal ratio as a percentage."""
    return f"{value * 100:.1f}%"


def generate_financial_answer(
    query: str,
    search_results: pd.DataFrame,
    stock_df: pd.DataFrame | None = None,
) -> str:
    """Generate a business-friendly answer from retrieved report context and optional stock metrics."""
    if search_results.empty:
        return f"I could not find relevant synthetic report context for the question. {DISCLAIMER}"

    lines = [f"Question: {query}", "", "Answer:"]
    for _, row in search_results.iterrows():
        revenue = _format_money(row["revenue"])
        net_income = _format_money(row["net_income"])
        margin = row.get("profit_margin")
        margin_text = _format_pct(margin) if pd.notna(margin) else "N/A"
        lines.append(
            f"- {row['company']} ({row['ticker']}) fiscal {int(row['fiscal_year'])}\n"
            f"  - Revenue: {revenue}\n"
            f"  - Net income: {net_income}\n"
            f"  - Profit margin: {margin_text}\n"
            f"  - Key risks: {row['risk_factors']}\n"
            f"  - Management summary: {row['management_summary']}"
        )

        if stock_df is not None and not stock_df.empty:
            stock_match = stock_df[stock_df["ticker"].str.upper() == str(row["ticker"]).upper()]
            if not stock_match.empty:
                stock = stock_match.iloc[0]
                lines.append(
                    f"  Synthetic stock context: price ${stock['current_price']:.2f}, "
                    f"P/E {stock['pe_ratio']:.1f}, EPS {stock['eps']:.2f}, "
                    f"sentiment {stock['analyst_sentiment']}, volatility {stock['volatility_level']}."
                )

    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)
