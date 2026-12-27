# FinSight-Chem: Final Project Report

**Chemineers Winter Project 2026–27**  
**Scope:** 5 NSE/BSE-listed Indian Chemical Engineering Firms (`DEEPAKNTR`, `GNFC`, `SRF`, `AARTIIND`, `TATACHEM`), FY25 Ind AS Consolidated Statements (Normalized to INR Crore).

---

## 1. Problem Statement
Extracting financial and feedstock risk data from Indian chemical engineering annual reports is error-prone for standard chat LLMs due to:
1. **Unit & Scope Slips:** Mixing INR lakh, million, and crore, or mixing standalone and consolidated figures.
2. **Silent Hallucinations:** Un-grounded models fabricate numbers or answer out-of-scope questions instead of abstaining.
3. **Domain Blind Spots:** Ignoring how raw material pass-through clauses, USD/INR import exposure, and balance-sheet working capital govern downside EBITDA and credit risk.

---

## 2. Method & Architecture (5 Steps)

1. **Step 1 — Ingestion, Regex Normalization & Parser v0:**
   - Curated FY25 consolidated financials, live `yfinance` market snapshots, feedstock exposures, and credit ratings for 5 chemical firms (`src/ingestion/firms.py`).
   - Built Indian number parser (`(1,234.56)` -> `-1234.56`, lakh/million -> INR crore) (`src/utils/numbers.py`), 7 financial ratios (`src/finance/ratios.py`), and PyMuPDF PDF Parser v0 (`src/ingestion/pdf_parser.py`).
2. **Step 2 — Hybrid RAG & DuckDB Analytics:**
   - Section- and table-aware chunking (`src/rag/chunker.py`) + BM25 and dense cosine embeddings fused via Reciprocal Rank Fusion (`src/rag/retriever.py`).
   - Pydantic structured extraction with validation-retry (`src/rag/extractor.py`), quote-then-answer grounding with `"insufficient evidence"` abstention (`src/rag/qa.py`), and DuckDB read-only SQL views (`src/analytics/sql_store.py`).
3. **Step 3 — Reconciliation, Error Taxonomy & Credit Risk:**
   - Accounting cross-checks rejecting balance-sheet imbalances, EBITDA mismatches, and segment-sum errors (`src/finance/validation.py`).
   - 20-item gold error taxonomy (`ok`, `unit`, `scope`, `year`, `missing`, `magnitude`) with Cohen's $\kappa$ (`src/eval/error_taxonomy.py`).
   - Altman $Z''$-score (Emerging-Market variant) compared against CRISIL/ICRA/Acuité ratings (`src/risk/credit.py`).
4. **Step 4 — Monte Carlo Risk Engine & LangGraph Agent:**
   - 10,000-path correlated commodity + FX Monte Carlo simulation computing 95% VaR & CVaR ($\text{CVaR} \ge \text{VaR}$) and convergence diagnostics (`src/risk/monte_carlo.py`).
   - $\pm 10\%$ and $\pm 20\%$ feedstock/FX sensitivity tables at 0%, 50%, 100% pass-through (`src/risk/sensitivity.py`), Student-$t$ vs Gaussian copula 99% joint tail loss & MVHR hedging (`src/risk/copula_hedge.py`).
   - LangGraph router (`retrieve` | `sql` | `compute`) (`src/agent/graph.py`), MCP 2.x server (`src/agent/mcp_server.py`), and structured tracing (`src/agent/tracing.py`).
5. **Step 5 — Evaluation Benchmark, Streamlit App & Risk Memos:**
   - RAGAS-style faithfulness/relevance/context-precision eval on 30 samples + 120-trial paired bootstrap 95% CI benchmark (`src/eval/llm_eval.py`).
   - Interactive Streamlit dashboard (`app.py`) and firm-level risk memos (`docs/RISK_MEMOS.md`).

---

## 3. Key Quantitative Results

- **Retrieval & Abstention (Step 2):** On 30 benchmark questions, `Hit-rate@5 = 1.000` and `MRR = 1.000`; on 10 unanswerable questions, **Abstention Rate = 100.0%**, **False-Answer Rate = 0.0%**.
- **Validation & Error Taxonomy (Step 3):** 5/5 firms passed reconciliation; planted balance-sheet error rejected (`confidence="REJECTED"`). On 20 gold outputs, `Cohen's kappa = 0.882`.
- **Credit & Risk Findings (Steps 3–4):**
  - **GNFC** holds a net-cash balance sheet (`ND/EBITDA = -0.12x`, `Z'' = 12.16` Safe), yet low FY25 operating EBITDA (`615` Cr) yields high relative commodity VaR (`111.3%` of EBITDA).
  - **Aarti Industries** shows the tightest credit cushion (`ND/EBITDA = 3.53x`, `Current Ratio = 0.84x`, `Z'' = 5.92` near the `5.85` Grey threshold) vs disclosed `CRISIL AA / Stable`, though high contractual pass-through (`~72%`) tempers marginal feedstock VaR (`28.9%` of EBITDA).
  - **SRF** leads on profitability (`20.2%` EBITDA margin, `Z'' = 7.50` matching `AA`) with low earnings-at-risk (`12.4%` VaR/EBITDA).
- **End-to-End Eval (Step 5):**
  - 30-sample RAG eval: `Faithfulness = 1.000`, `Relevance = 0.890`, `Context Precision = 1.000`, Judge-Human $\kappa = 0.651$.
  - 120-trial paired benchmark (95% bootstrap CI): **FinSight-Chem** `100.0% [100.0%, 100.0%]` accuracy (`0.0%` silent error) vs **Baseline Un-grounded Chat** `48.3% [39.2%, 57.5%]` accuracy (`51.7% [42.5%, 60.8%]` silent error).

---

## 4. Limits & Next Steps
- **Sample Size:** Cross-sectional coverage is 5 firms (FY25 consolidated); backtests and metrics are sanity checks rather than population-wide statistical proof.
- **Offline Calibration:** In the absence of live `.env` API keys, extraction, routing, and chat-baseline comparisons use deterministic rule/proxy pipelines; adding a `GEMINI_API_KEY` in `.env` enables live Gemini 2.5 Flash structured extraction and Q&A.
- **Multi-Year Time Series:** Ingesting quarterly/5-year PDF filings into `data/raw/` via `scripts/parse_report.py` will allow empirical estimation of firm-specific feedstock-to-margin pass-through lags.
