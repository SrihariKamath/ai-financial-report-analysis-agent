# Architecture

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
    M --> N[LLM-as-Judge Style Evaluator]

    C --> O[Agent Tools]
    O --> P[Company Comparison / Risk Detection / Profitability Ranking]

    N --> Q[Streamlit App]
    P --> Q
```
