# FinSight-Chem

**Financial, Feedstock & Risk Intelligence for Indian Chemical Engineering Firms**  
*Chemineers Winter Project 2026–27*

FinSight-Chem is an end-to-end financial document parsing, grounded RAG, credit risk, and Monte Carlo commodity/FX risk modeling pipeline tailored for Indian listed chemical engineering companies (Ind AS reporting, INR crore normalization).

---

## 5-Step Project Plan

| Step | Roadmap Alignment | Core Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Step 1** | Week 0 & Week 1 | Local Git repo & hygiene, 5-firm chemical engineering dataset (FY25 consolidated), Indian number/unit regex normalizer, PyMuPDF PDF Parser v0, 7 financial ratios & feedstock value-chain table | **Completed** |
| **Step 2** | Week 2 | Section/table-aware chunking, Hybrid RAG (BM25 + dense embeddings + RRF), Pydantic structured extraction, grounding/abstention, DuckDB analytics, Hit-rate@5 & MRR benchmark | **Completed** |
| **Step 3** | Week 3 | Strict INR crore & standalone/consolidated scope validation, accounting cross-check reconciliation, error taxonomy gold set, Altman $Z''$-score & CRISIL/ICRA rating comparison | **Completed** |
| **Step 4** | Week 4 | 10,000-path Monte Carlo EBITDA simulation under feedstock/FX shocks, 95% VaR & CVaR, pass-through sensitivity tables, LangGraph tool-calling agent (+ MCP server) | **Completed** |
| **Step 5** | Week 5 | Faithfulness & accuracy eval with bootstrap 95% CIs, Streamlit dashboard (firm selector, metrics, flags, grounded chat), final risk memos & demo | Pending |

See [docs/ROADMAP_5_STEPS.md](docs/ROADMAP_5_STEPS.md) for the full task-by-task breakdown mapped to the FinSight-Chem Learning Roadmap.

---

## Covered Firms (Step 1)

1. **Deepak Nitrite Ltd** (`DEEPAKNTR.NS` / BSE: `506401`) — Phenolics, intermediates, fine & specialty chemicals
2. **Gujarat Narmada Valley Fertilizers & Chemicals Ltd** (`GNFC.NS` / BSE: `500670`) — TDI, acetic acid, formic acid, aniline, fertilizers
3. **SRF Ltd** (`SRF.NS` / BSE: `503806`) — Fluorochemicals, specialty chemicals, packaging films
4. **Aarti Industries Ltd** (`AARTIIND.NS` / BSE: `524208`) — Benzene & toluene-based specialty chemicals
5. **Tata Chemicals Ltd** (`TATACHEM.NS` / BSE: `500770`) — Soda ash, sodium bicarbonate, specialty silica

---

## Quickstart (Step 1)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure API keys (for Step 2+)
cp .env.example .env

# 3. Run Step 1 ingestion, ratio computation & PDF parsing
python scripts/run_step1_ingest.py

# 4. Run unit tests
python -m unittest discover -s tests -v
```

> **Repo Hygiene Note:** Never commit `.env` API keys or raw annual report PDFs (`data/raw/*.pdf` is gitignored).
