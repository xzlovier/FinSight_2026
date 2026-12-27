# FinSight-Chem

**Financial, Feedstock & Risk Intelligence for Indian Chemical Engineering Firms**  
*Chemineers Winter Project 2026–27*

FinSight-Chem is a reproducible, end-to-end financial parsing, Hybrid RAG, DuckDB analytics, Altman $Z''$ credit scoring, Monte Carlo VaR/CVaR, and LangGraph agent system for 5 Indian listed chemical engineering companies (Ind AS consolidated scope, normalized to INR crore).

---

## 5-Step Project Plan

| Step | Roadmap Alignment | Core Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Step 1** | Week 0 & Week 1 | Local Git repo & hygiene, 5-firm chemical dataset (FY25 consolidated + live `yfinance`), Indian number/unit regex normalizer, PyMuPDF PDF Parser v0, 7 financial ratios & feedstock table | **Completed** |
| **Step 2** | Week 2 | Section/table-aware chunking, Hybrid RAG (BM25 + dense embeddings + RRF), Pydantic structured extraction, grounding/abstention, DuckDB analytics, Hit-rate@5 & MRR benchmark | **Completed** |
| **Step 3** | Week 3 | Strict INR crore & standalone/consolidated scope validation, accounting cross-check reconciliation, error taxonomy gold set, Altman $Z''$-score & CRISIL/ICRA rating comparison | **Completed** |
| **Step 4** | Week 4 | 10,000-path Monte Carlo EBITDA simulation under feedstock/FX shocks, 95% VaR & CVaR, pass-through sensitivity tables, copulas/hedging, LangGraph agent & MCP server | **Completed** |
| **Step 5** | Week 5 | RAGAS-style evaluation & 95% bootstrap CIs, interactive Streamlit dashboard (`app.py`), 5-firm risk memos (`docs/RISK_MEMOS.md`), and final report (`docs/FINAL_REPORT.md`) | **Completed** |

See [docs/ROADMAP_5_STEPS.md](docs/ROADMAP_5_STEPS.md), [docs/RISK_MEMOS.md](docs/RISK_MEMOS.md), and [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md).

---

## Covered Firms (FY25 Consolidated)

1. **Deepak Nitrite Ltd** (`DEEPAKNTR.NS` / BSE: `506401`) — Advanced intermediates & phenolics
2. **Gujarat Narmada Valley Fertilizers & Chemicals Ltd** (`GNFC.NS` / BSE: `500670`) — TDI, acetic acid, formic acid, fertilizers
3. **SRF Ltd** (`SRF.NS` / BSE: `503806`) — Fluorochemicals, specialty chemicals, packaging films
4. **Aarti Industries Ltd** (`AARTIIND.NS` / BSE: `524208`) — Benzene & toluene specialty chemicals
5. **Tata Chemicals Ltd** (`TATACHEM.NS` / BSE: `500770`) — Soda ash, sodium bicarbonate, basic chemistry

---

## Quickstart (Cold Run in < 10 Minutes)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. (Optional) Configure Gemini API key for live LLM calls
cp .env.example .env

# 3. Run the 5-step pipeline end-to-end
python scripts/run_step1_ingest.py --skip-network   # or omit flag to fetch live yfinance snapshots
python scripts/run_step2_rag.py
python scripts/run_step3_credit.py
python scripts/run_step4_risk_agent.py
python scripts/run_step5_eval.py

# 4. Run full automated test suite (Steps 1–5 + headless Streamlit test)
python -m unittest discover -s tests -v

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py
```

### Optional: Run the MCP Tool Server
```bash
python src/agent/mcp_server.py
```

> **Repo Hygiene Note:** Never commit `.env` API keys or raw annual report PDFs (`data/raw/*.pdf` is gitignored).
