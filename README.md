# AI Financial Report Analysis Agent

## Overview

AI Financial Report Analysis Agent is a runnable portfolio project that analyzes synthetic company financial reports. It answers natural language questions, retrieves relevant report context, compares financial KPIs, identifies risk factors, generates analyst-style summaries, and evaluates generated answers with a lightweight rule-based judge.

The default demo works locally without paid API keys. All financial reports and stock metrics in this repository are synthetic demo values and should not be treated as official company data.

## Business Problem

Financial analysts often need to inspect annual report narratives, compare KPI trends, and summarize risk factors across companies. This project demonstrates how a practical AI assistant can combine retrieval, financial ratio calculations, and structured evaluation to make report review faster and easier to explain.

## Solution

The app uses a hybrid retrieval workflow. It first checks whether the question contains an exact ticker or company name, such as AAPL, MSFT, Nvidia, or Amazon. If an exact match is found, those company records are prioritized. If no exact match exists, the app embeds report text with SentenceTransformers and ranks records using sklearn cosine similarity.

Retrieved context is passed to a rule-based RAG-style answer generator. The generated answer is then scored by a lightweight judge evaluator across relevance, financial grounding, risk coverage, clarity, and completeness.

## Key Features

- Natural language Q&A over synthetic financial reports
- Exact ticker and company matching before semantic search
- SentenceTransformers embeddings with sklearn cosine similarity
- Financial ratio calculations for profit margin, gross margin, leverage, and cash flow margin
- Company comparison and KPI ranking tools
- Risk detection for leverage, losses, weak cash flow, and risk keywords
- Analyst-style report summaries without paid APIs
- Rule-based LLM-as-a-judge style answer evaluation
- Streamlit app for recruiter-friendly demos

## Tech Stack

- Python
- Pandas
- NumPy
- SentenceTransformers
- scikit-learn cosine similarity
- Streamlit
- python-dotenv

## Project Architecture

```mermaid
flowchart TD
    A[Financial Report CSV] --> B[Data Loader]
    B --> C[Financial Ratio Engine]
    B --> D[Report Text Corpus]
    D --> E[SentenceTransformer Embeddings]
    E --> F[Embedding Matrix]
    G[User Question] --> H[Query Handler]
    H --> I{Company or Ticker Found?}
    I -->|Yes| J[Exact Company/Ticker Match]
    I -->|No| K[Semantic Search]
    F --> K
    J --> L[Retrieved Financial Context]
    K --> L
    L --> M[RAG-Style Answer Generator]
    M --> N[Judge Evaluator]
    C --> O[Agent Tools]
    O --> P[Comparison / Risk / Ranking]
    N --> Q[Streamlit App]
    P --> Q
```

## Repository Structure

```text
ai-financial-report-analysis-agent/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── app.py
├── data/
│   ├── sample_financial_reports.csv
│   └── sample_stock_metrics.csv
├── notebooks/
│   └── financial_report_agent_demo.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── embedding_pipeline.py
│   ├── vector_search.py
│   ├── financial_metrics.py
│   ├── report_generator.py
│   ├── judge_evaluator.py
│   └── agent_tools.py
├── outputs/
│   └── sample_financial_agent_responses.md
└── diagrams/
    └── architecture.md
```

## Sample Questions

- Summarize Apple's revenue and profitability.
- Compare Microsoft and Nvidia margins.
- What risks are mentioned for Tesla?
- Which companies have the strongest profitability?
- Generate an analyst brief for Amazon.
- Evaluate the financial position of JPM.

## How to Run Locally

```bash
git clone https://github.com/SrihariKamath/ai-financial-report-analysis-agent.git
cd ai-financial-report-analysis-agent
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Mac/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and run the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Sample Output

Question: Summarize Apple's revenue and profitability.

Answer: Apple (AAPL) fiscal 2024 generated synthetic revenue of $394.2B and net income of $101.4B, producing a net profit margin of 25.7%. Key risks include regulation, cybersecurity, and supply chain concentration. Management highlighted services expansion, AI-enabled product features, and margin discipline.

This is a synthetic demo analysis and not financial advice.

## Evaluation Framework

The evaluator is rule-based and does not require paid LLM access. It scores generated answers from 1 to 5 across:

- Relevance
- Financial grounding
- Risk coverage
- Clarity
- Completeness

The output includes each category score, an overall score, and short feedback.

## My Enhancements

- Converted a notebook-style concept into a modular, recruiter-friendly application
- Added synthetic financial report and stock metric datasets
- Implemented exact ticker/company routing before semantic retrieval
- Added reusable financial analytics tools for comparisons, rankings, risk detection, and sector summaries
- Built a Streamlit UI for interactive demos
- Added a lightweight judge evaluator to measure response quality without paid APIs
- Documented architecture, sample outputs, and reproducible setup steps

## Future Improvements

- Add optional real public filing ingestion for educational use
- Add charts for revenue, profitability, leverage, and risk trends
- Add optional LLM provider integrations through environment variables
- Persist embeddings locally for faster startup
- Add unit tests for retrieval, ratio calculations, and evaluator scoring

## Resume Summary

**AI Financial Report Analysis Agent | Python, SentenceTransformers, Streamlit, RAG, Financial Analytics**

Built an AI-powered financial report analysis assistant that uses semantic search and rule-based RAG-style response generation to answer questions from synthetic company financial reports. Developed tools for KPI extraction, profitability ranking, company comparison, risk detection, analyst brief generation, and LLM-as-a-judge style answer evaluation. Created a modular Python pipeline with Streamlit UI, exact ticker/company matching, financial ratio calculations, and synthetic financial datasets for reproducible local testing.

## Disclaimer

This repository uses synthetic demo financial reports and synthetic stock metrics. It does not contain private financial reports, official financial statements, or real-time market data. The app is for educational and portfolio demonstration purposes only and does not provide financial advice, investment advice, or buy/sell/hold recommendations.
