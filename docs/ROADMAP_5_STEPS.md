# FinSight-Chem: 5-Step Execution Plan

Mapped directly to the **FinSight-Chem: Learning Roadmap (Chemineers Winter Project 2026–27)**.

---

## Step 1: Repo Setup, 5 Chemical Firms Ingestion & Parser v0 (Weeks 0–1)
- **Repo & Hygiene (Z2, B4):** Git repository, `.gitignore` excluding `.env` and `data/raw/*.pdf`, `.env.example`, `requirements.txt`, `README.md`.
- **Annual Report Anatomy & 3 Statements (A1, A2):** Map Ind AS sections (MD&A, BRSR, Standalone vs Consolidated P&L, Balance Sheet, Cash Flow, Notes) and reconcile EBITDA and Net Debt.
- **5-Firm Dataset & Key Ratios (A3, A4, B1):** Fetch FY25 financials, market data, main feedstocks, pass-through commentary, and credit ratings for 5 chemical engineering firms; compute 7 key ratios (`EBITDA margin`, `ROCE`, `ND/EBITDA`, `Interest Cover`, `Current Ratio`, `Capex/OCF`, `Raw Material % of Sales`).
- **Regex & PDF Parser v0 (B2, B3):** Normalize Indian accounting numbers (`(1,234.56)` -> `-1234.56`, lakh/crore/million -> INR crore) and build a PyMuPDF parser extracting text blocks with page numbers, tables, and OCR-needed page flags.

## Step 2: Hybrid RAG, Structured Extraction & DuckDB (Week 2)
- **Chunking & Indexing (C3, C4):** Section-aware and table-aware chunking with metadata (`firm`, `fy`, `scope`, `page`); Chroma dense index + `rank_bm25` fused via Reciprocal Rank Fusion (RRF).
- **Structured Output (C2):** Pydantic-validated extraction with automatic retry on schema/unit failure.
- **Grounding & Retrieval Eval (C5, C6):** 30-question dev/test benchmark with gold pages (`Hit-rate@5`, `MRR`) + 10 unanswerable questions measuring abstention rate.
- **SQL Analytics (B5):** DuckDB queries directly over processed financial CSVs/DataFrames.

## Step 3: Schema Normalization, Reconciliation & Credit Risk (Week 3)
- **Schema & Cross-Checks (D1, D2):** Enforce INR crore units and `standalone`/`consolidated` scope flags; reject invalid accounting identities (`EBITDA = Revenue - Costs`, Balance Sheet balance) with audit logs.
- **Gold Set & Error Taxonomy (D3):** Categorize silent vs loud errors (`unit`, `scope`, `year`, `missing`) across 20 outputs.
- **Credit Risk Engine (A5, E0):** Implement Altman $Z''$-score (emerging-market variant) for all 5 firms and compare credit buckets against disclosed CRISIL/ICRA/Acuité ratings.

## Step 4: Monte Carlo Risk Engine & LangGraph Agent (Week 4)
- **Monte Carlo Simulation (E2, E3):** Simulate 10,000 paths of EBITDA under historical feedstock and USD/INR FX shocks; compute 95% VaR and CVaR (`CVaR >= VaR`) with convergence checks.
- **Commodity & FX Sensitivity (E4):** Generate $\pm 10\%$ and $\pm 20\%$ feedstock/FX EBITDA sensitivity grids at 0%, 50%, and 100% pass-through.
- **Tool-Calling Agent (F1, F2, F3, F4):** Build `get_metric(firm, fy, field)` and LangGraph router (`retrieve` vs `SQL` vs `compute`), optionally exposed via MCP and traced.

## Step 5: Evaluation Benchmark, Streamlit App & Final Report (Week 5)
- **Eval & Bootstrap CIs (G1, G2):** Measure faithfulness, answer relevance, and accuracy across 3 repeats with 95% bootstrap confidence intervals vs baseline chat.
- **Streamlit App (G3):** Interactive UI with firm selector, normalized metrics table, reconciliation/risk flags, Monte Carlo histograms, and grounded Q&A chat.
- **Final Deliverables (G4):** Firm-level risk memos, technical report, and cold-run reproducible README.
