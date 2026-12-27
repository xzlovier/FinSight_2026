"""Registry and live market/document fetchers for 5 Indian chemical engineering firms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf
from pydantic import BaseModel

from src.finance.ratios import FirmFinancials


class ChemicalFirmProfile(BaseModel):
    """Domain metadata, feedstock exposure, and document links for a chemical firm."""

    firm_id: str
    firm_name: str
    ticker_nse: str
    bse_code: str
    sub_sector: str
    main_feedstocks: list[str]
    import_exposure_note: str
    pass_through_tier: str  # "High", "Medium", "Low-Medium"
    pass_through_statement: str
    annual_report_url: str
    ir_portal_url: str
    credit_rating: str
    rating_agency: str


FIRMS_REGISTRY: list[ChemicalFirmProfile] = [
    ChemicalFirmProfile(
        firm_id="DEEPAKNTR",
        firm_name="Deepak Nitrite Ltd",
        ticker_nse="DEEPAKNTR.NS",
        bse_code="506401",
        sub_sector="Advanced Intermediates & Phenolics",
        main_feedstocks=["Benzene", "Propylene", "Cumene", "Toluene", "Ammonia"],
        import_exposure_note="Moderate-to-high (~35-45% imported feedstocks like cumene/benzene derivatives; expanding backward integration via DCTL)",
        pass_through_tier="Medium",
        pass_through_statement="Formula-linked pricing on select bulk/phenolic contracts mitigates raw material swings with a 1-quarter lag.",
        annual_report_url="https://54thannualintegratedreport.godeepak.com/",
        ir_portal_url="https://www.godeepak.com/",
        credit_rating="AA / Stable",
        rating_agency="ICRA",
    ),
    ChemicalFirmProfile(
        firm_id="GNFC",
        firm_name="Gujarat Narmada Valley Fertilizers & Chemicals Ltd",
        ticker_nse="GNFC.NS",
        bse_code="500670",
        sub_sector="Industrial Chemicals (TDI, Acetic Acid) & Fertilizers",
        main_feedstocks=["Natural Gas / LNG", "Toluene", "Methanol", "Benzene", "Rock Phosphate"],
        import_exposure_note="High LNG/toluene sensitivity (~40-50% imported/import-parity linked); hedged partly via IOCL oil-linked gas contracts",
        pass_through_tier="Low-Medium",
        pass_through_statement="Fertilizer segment enjoys GoI subsidy pass-through for gas; TDI/acetic acid margins track global import parity and anti-dumping protection.",
        annual_report_url="https://www.gnfc.in/statistics-annual-report/",
        ir_portal_url="https://www.gnfc.in/statistics-annual-report/",
        credit_rating="AA / Stable",
        rating_agency="Acuite / CARE",
    ),
    ChemicalFirmProfile(
        firm_id="SRF",
        firm_name="SRF Ltd",
        ticker_nse="SRF.NS",
        bse_code="503806",
        sub_sector="Fluorochemicals, Specialty Chemicals & Packaging Films",
        main_feedstocks=["Fluorspar", "Anhydrous Hydrogen Fluoride (AHF)", "Methanol", "Chlorine", "PTA / MEG"],
        import_exposure_note="Moderate (~35-45% fluorspar/specialty intermediates imported); mitigated by captive AHF backward integration",
        pass_through_tier="High",
        pass_through_statement="Long-term specialty & refrigerant B2B contracts include monthly/quarterly raw material pass-through clauses.",
        annual_report_url="https://www.srf.com/investors/financial-reports/annual-reports",
        ir_portal_url="https://www.srf.com/annual-report-2024-25/",
        credit_rating="AA+ / Stable",
        rating_agency="CRISIL",
    ),
    ChemicalFirmProfile(
        firm_id="AARTIIND",
        firm_name="Aarti Industries Ltd",
        ticker_nse="AARTIIND.NS",
        bse_code="524208",
        sub_sector="Benzene & Toluene Value-Chain Specialty Chemicals",
        main_feedstocks=["Benzene", "Toluene", "Nitric Acid", "Chlorine", "Caustic Soda"],
        import_exposure_note="Low-to-moderate (~20-30% imported; domestic benzene sourced predominantly from Indian refineries on import-parity pricing)",
        pass_through_tier="High",
        pass_through_statement="Multi-year customer contracts in pharma/agro intermediates pass through benzene price changes on a monthly/quarterly reset.",
        annual_report_url="https://www.aarti-industries.com/investors/annual-reports",
        ir_portal_url="https://www.aarti-industries.com/",
        credit_rating="AA / Stable",
        rating_agency="CRISIL",
    ),
    ChemicalFirmProfile(
        firm_id="TATACHEM",
        firm_name="Tata Chemicals Ltd",
        ticker_nse="TATACHEM.NS",
        bse_code="500770",
        sub_sector="Basic Chemistry (Soda Ash, Bicarbonate) & Specialty",
        main_feedstocks=["Limestone", "Metallurgical Coke", "Industrial Salt / Brine", "Trona Ore", "Thermal Coal / Gas"],
        import_exposure_note="Low domestic feedstock import (~15-25% for met coke/coal), high global energy/freight sensitivity across US/UK/Kenya plants",
        pass_through_tier="Low-Medium",
        pass_through_statement="B2B contracts seek energy and freight pass-through, though Chinese soda ash oversupply caps full pricing power in downcycles.",
        annual_report_url="https://www.tatachemicals.com/upload/pdf/integrated-annual-report-fy-2024-25.pdf",
        ir_portal_url="https://www.tatachemicals.com/investors/financial-reports",
        credit_rating="AA+ / Stable",
        rating_agency="CRISIL",
    ),
]


# Verified FY25 Consolidated figures normalized to INR Crore
FY25_CONSOLIDATED_FINANCIALS: list[FirmFinancials] = [
    FirmFinancials(
        firm_id="DEEPAKNTR",
        firm_name="Deepak Nitrite Ltd",
        ticker_nse="DEEPAKNTR.NS",
        bse_code="506401",
        fy="FY25",
        scope="consolidated",
        unit="INR_crore",
        revenue_from_operations=8282.0,
        raw_material_cost=5681.0,
        ebitda_reported=1092.0,
        depreciation=195.4,
        interest_expense=30.8,
        pbt=953.0,
        pat=697.4,
        total_debt=1528.0,
        cash_and_equivalents=123.9,
        net_worth=5425.0,
        current_assets=3297.1,
        current_liabilities=922.8,
        cfo=626.6,
        capex=1136.3,
        credit_rating="AA / Stable",
        rating_agency="ICRA",
        source_note="FY25 Consolidated filings / ICRA rationale (operating EBITDA excl. other income ~1092 Cr; incl. other income ~1176 Cr)",
    ),
    FirmFinancials(
        firm_id="GNFC",
        firm_name="Gujarat Narmada Valley Fertilizers & Chemicals Ltd",
        ticker_nse="GNFC.NS",
        bse_code="500670",
        fy="FY25",
        scope="consolidated",
        unit="INR_crore",
        revenue_from_operations=7892.0,
        raw_material_cost=4454.0,
        ebitda_reported=615.0,
        depreciation=302.8,
        interest_expense=23.0,
        pbt=790.4,
        pat=585.5,
        total_debt=1.0,
        cash_and_equivalents=74.2,
        net_worth=8198.0,
        current_assets=5359.0,
        current_liabilities=1147.0,
        cfo=605.2,
        capex=452.9,
        credit_rating="AA / Stable",
        rating_agency="Acuite / CARE",
        source_note="FY25 Consolidated disclosures (operating EBITDA excl. Rs 501 Cr other income = 615 Cr; total EBITDA = 1116 Cr)",
    ),
    FirmFinancials(
        firm_id="SRF",
        firm_name="SRF Ltd",
        ticker_nse="SRF.NS",
        bse_code="503806",
        fy="FY25",
        scope="consolidated",
        unit="INR_crore",
        revenue_from_operations=14693.0,
        raw_material_cost=7574.0,
        ebitda_reported=2970.0,
        depreciation=771.5,
        interest_expense=376.0,
        pbt=2173.5,
        pat=1250.8,
        total_debt=4641.0,
        cash_and_equivalents=334.0,
        net_worth=12625.2,
        current_assets=6129.6,
        current_liabilities=5429.9,
        cfo=2487.0,
        capex=1200.0,
        credit_rating="AA+ / Stable",
        rating_agency="CRISIL",
        source_note="FY25 Consolidated audited results & CRISIL rating rationale",
    ),
    FirmFinancials(
        firm_id="AARTIIND",
        firm_name="Aarti Industries Ltd",
        ticker_nse="AARTIIND.NS",
        bse_code="524208",
        fy="FY25",
        scope="consolidated",
        unit="INR_crore",
        revenue_from_operations=7269.0,
        raw_material_cost=5258.0,
        ebitda_reported=1016.0,
        depreciation=434.3,
        interest_expense=275.4,
        pbt=307.2,
        pat=331.0,
        total_debt=3789.0,
        cash_and_equivalents=199.4,
        net_worth=5605.0,
        current_assets=2894.7,
        current_liabilities=3466.4,
        cfo=1242.0,
        capex=1386.0,
        credit_rating="AA / Stable",
        rating_agency="CRISIL",
        source_note="FY25 Consolidated results & CRISIL rationale (million-unit filings normalized to INR crore)",
    ),
    FirmFinancials(
        firm_id="TATACHEM",
        firm_name="Tata Chemicals Ltd",
        ticker_nse="TATACHEM.NS",
        bse_code="500770",
        fy="FY25",
        scope="consolidated",
        unit="INR_crore",
        revenue_from_operations=14887.0,
        raw_material_cost=2560.0,
        ebitda_reported=1953.0,
        depreciation=1123.0,
        interest_expense=563.0,
        pbt=521.0,
        pat=387.0,
        total_debt=7072.0,
        cash_and_equivalents=548.0,
        net_worth=22501.0,
        current_assets=6720.0,
        current_liabilities=6139.0,
        cfo=1761.0,
        capex=2005.0,
        credit_rating="AA+ / Stable",
        rating_agency="CRISIL",
        source_note="FY25 86th Integrated Annual Report & CRISIL rationale (energy/power costs sit outside raw material line)",
    ),
]


def build_feedstock_dataframe(profiles: list[ChemicalFirmProfile] | None = None) -> pd.DataFrame:
    """Create the Proof Task A4 table: firm x main feedstocks, import note, pass-through."""
    items = profiles or FIRMS_REGISTRY
    rows = [
        {
            "firm_id": p.firm_id,
            "firm_name": p.firm_name,
            "sub_sector": p.sub_sector,
            "main_feedstocks": ", ".join(p.main_feedstocks),
            "import_exposure_note": p.import_exposure_note,
            "pass_through_tier": p.pass_through_tier,
            "pass_through_statement": p.pass_through_statement,
        }
        for p in items
    ]
    return pd.DataFrame(rows)


def fetch_yfinance_snapshots(profiles: list[ChemicalFirmProfile] | None = None) -> list[dict[str, Any]]:
    """Fetch live market & trailing fundamental snapshots via yfinance for the 5 firms."""
    items = profiles or FIRMS_REGISTRY
    snapshots: list[dict[str, Any]] = []
    for firm in items:
        entry: dict[str, Any] = {
            "firm_id": firm.firm_id,
            "firm_name": firm.firm_name,
            "ticker_nse": firm.ticker_nse,
        }
        try:
            ticker = yf.Ticker(firm.ticker_nse)
            info = ticker.info or {}
            market_cap_inr = info.get("marketCap")
            entry.update(
                {
                    "status": "ok",
                    "currency": info.get("currency", "INR"),
                    "current_price_inr": info.get("currentPrice") or info.get("regularMarketPrice"),
                    "market_cap_crore": round(market_cap_inr / 1e7, 2) if market_cap_inr else None,
                    "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
                    "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
                    "trailing_pe": info.get("trailingPE"),
                    "ev_to_ebitda": info.get("enterpriseToEbitda"),
                    "beta": info.get("beta"),
                    "sector": info.get("sector"),
                    "industry": info.get("industry"),
                }
            )
        except Exception as exc:
            entry.update({"status": "error", "error": str(exc)})
        snapshots.append(entry)
    return snapshots


def download_direct_pdfs(
    output_dir: str | Path,
    profiles: list[ChemicalFirmProfile] | None = None,
    timeout_sec: int = 30,
) -> list[dict[str, Any]]:
    """Download any direct PDF annual report URLs into `output_dir` (gitignored)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = profiles or FIRMS_REGISTRY
    results: list[dict[str, Any]] = []

    headers = {"User-Agent": "Mozilla/5.0 (compatible; FinSight-Chem/0.1)"}
    for firm in items:
        url = firm.annual_report_url
        if not url.lower().endswith(".pdf"):
            results.append(
                {
                    "firm_id": firm.firm_id,
                    "url": url,
                    "status": "skipped_portal_url",
                    "local_path": None,
                }
            )
            continue

        dest = out_dir / f"{firm.firm_id}_AR_FY25.pdf"
        try:
            resp = requests.get(url, headers=headers, timeout=timeout_sec, stream=True)
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "").lower()
            if "pdf" not in content_type and not resp.content[:4] == b"%PDF":
                results.append(
                    {
                        "firm_id": firm.firm_id,
                        "url": url,
                        "status": f"unexpected_content_type:{content_type}",
                        "local_path": None,
                    }
                )
                continue
            with dest.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
            results.append(
                {
                    "firm_id": firm.firm_id,
                    "url": url,
                    "status": "downloaded",
                    "local_path": str(dest),
                    "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
                }
            )
        except Exception as exc:
            results.append(
                {
                    "firm_id": firm.firm_id,
                    "url": url,
                    "status": f"error:{exc}",
                    "local_path": None,
                }
            )
    return results


def export_registry_json(path: str | Path) -> Path:
    """Write the 5-firm registry metadata to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [firm.model_dump() for firm in FIRMS_REGISTRY]
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
