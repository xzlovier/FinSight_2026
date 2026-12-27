"""Project paths and runtime configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INTERIM_DATA_DIR = DATA_DIR / "interim"
DOCS_DIR = PROJECT_ROOT / "docs"

DEFAULT_SCOPE = "consolidated"
DEFAULT_UNIT = "INR_crore"
