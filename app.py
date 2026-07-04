"""Streamlit app for the AI Financial Report Analysis Agent."""

import streamlit as st

from src.agent_tools import (
    compare_two_companies,
    get_high_risk_companies,
    get_top_profitability_companies,
    summarize_sector_performance,
)
from src.config import MODEL_NAME, REPORTS_PATH, STOCK_METRICS_PATH, TOP_K
from src.data_loader import create_report_corpus, load_financial_reports, load_stock_metrics
from src.embedding_pipeline import generate_embeddings, load_embedding_model
from src.financial_metrics import add_financial_ratios
from src.judge_evaluator import evaluate_generated_report
from src.report_generator import generate_financial_answer
from src.vector_search import search_reports


st.set_page_config(page_title="AI Financial Report Analysis Agent", layout="wide")


@st.cache_data
def load_data():
    """Load and enrich synthetic financial datasets."""
    reports = add_financial_ratios(load_financial_reports(REPORTS_PATH))
    stocks = load_stock_metrics(STOCK_METRICS_PATH)
    return reports, stocks


@st.cache_resource
def get_model():
    """Load the local embedding model once per Streamlit session."""
    return load_embedding_model(MODEL_NAME)


@st.cache_data
def get_embeddings(corpus: list[str], model_name: str):
    """Generate cached embeddings for report text."""
    model = get_model()
    return generate_embeddings(corpus, model)


def format_ratio_columns(df):
    """Format ratio columns for Streamlit display."""
    formatted = df.copy()
    for column in ["profit_margin", "gross_margin", "debt_to_assets", "cash_flow_margin"]:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(lambda value: f"{value * 100:.1f}%")
    return formatted


def format_report_context(df):
    """Format retrieved report context for concise Streamlit display."""
    useful_columns = [
        "report_id",
        "company",
        "ticker",
        "fiscal_year",
        "revenue",
        "net_income",
        "profit_margin",
        "gross_margin",
        "debt_to_assets",
        "cash_flow_margin",
        "risk_factors",
        "similarity_score",
    ]
    available_columns = [column for column in useful_columns if column in df.columns]
    formatted = format_ratio_columns(df[available_columns])
    for column in ["revenue", "net_income"]:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(lambda value: f"${value:,.1f}B")
    if "similarity_score" in formatted.columns:
        formatted["similarity_score"] = formatted["similarity_score"].map(lambda value: f"{value:.3f}")
    return formatted


def show_evaluation_metrics(evaluation):
    """Render evaluator scores without exposing raw JSON."""
    labels = [
        ("Relevance", "relevance"),
        ("Financial Grounding", "financial_grounding"),
        ("Risk Coverage", "risk_coverage"),
        ("Clarity", "clarity"),
        ("Completeness", "completeness"),
        ("Overall Score", "overall_score"),
    ]
    columns = st.columns(len(labels))
    for column, (label, key) in zip(columns, labels):
        value = evaluation.get(key, "N/A")
        column.metric(label, value)


st.title("AI Financial Report Analysis Agent")

st.subheader("Project overview")
st.write(
    "This app analyzes synthetic company financial reports using exact ticker/company matching, "
    "SentenceTransformers embeddings, sklearn cosine similarity, rule-based answer generation, "
    "and a lightweight judge evaluator. It is a demo system and does not provide financial advice."
)

reports_df, stock_df = load_data()
corpus = create_report_corpus(reports_df)
model = get_model()
embeddings = generate_embeddings(corpus, model)

example_questions = [
    "Summarize Apple's revenue and profitability.",
    "Compare Microsoft and Nvidia margins.",
    "What risks are mentioned for Tesla?",
    "Which companies have the strongest profitability?",
    "Generate an analyst brief for Amazon.",
    "Evaluate the financial position of JPM.",
]

st.subheader("Ask a financial report question")
query = st.text_input("Question", value=example_questions[0])
st.caption("Example questions: " + " | ".join(example_questions))

if query:
    results = search_reports(query, model, embeddings, reports_df, top_k=TOP_K)
    answer = generate_financial_answer(query, results, stock_df)
    evaluation = evaluate_generated_report(query, answer, results)

    st.subheader("Retrieved report context")
    st.dataframe(format_report_context(results), use_container_width=True)

    st.subheader("Assistant answer")
    st.markdown(answer)

    st.subheader("Report evaluation score")
    show_evaluation_metrics(evaluation)
    st.caption("The evaluator is rule-based and scores the answer using retrieved synthetic report context.")

st.subheader("Company comparison")
companies = sorted(reports_df["company"].unique())
col_a, col_b = st.columns(2)
with col_a:
    company_a = st.selectbox("Company A", companies, index=companies.index("Microsoft"))
with col_b:
    company_b = st.selectbox("Company B", companies, index=companies.index("Nvidia"))

comparison = compare_two_companies(company_a, company_b, reports_df)
st.dataframe(format_ratio_columns(comparison), use_container_width=True)

st.subheader("Top profitability ranking")
profitability_cols = [
    "company",
    "ticker",
    "fiscal_year",
    "revenue",
    "net_income",
    "profit_margin",
    "gross_margin",
]
st.dataframe(
    format_ratio_columns(get_top_profitability_companies(reports_df, 8)[profitability_cols]),
    use_container_width=True,
)

st.subheader("High-risk companies")
risk_df = get_high_risk_companies(reports_df)
risk_cols = [
    "company",
    "ticker",
    "fiscal_year",
    "debt_to_assets",
    "cash_flow_margin",
    "risk_flags",
    "risk_factors",
]
st.dataframe(format_ratio_columns(risk_df[risk_cols]), use_container_width=True)

st.subheader("Sector performance summary")
sector_summary = summarize_sector_performance(reports_df)
st.dataframe(format_ratio_columns(sector_summary), use_container_width=True)

st.caption("Synthetic demo data only. No buy, sell, or hold recommendation is provided.")
