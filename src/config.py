"""Shared configuration (owned by Person 1).

Changes to this file need a PR approved by all four people.
The model ID lives here and nowhere else.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader; never overrides variables already set."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

# --- Model / reproducibility -------------------------------------------------
MODEL_ID = "Qwen/Qwen3-1.7B"
SEED = 42

# --- Splits ------------------------------------------------------------------
TEST_SIZE = 200
VAL_SIZE = 200  # train = everything else
LEAKAGE_JACCARD = 0.8
SPOTCHECK_SIZE = 100
PILOT_SIZE = 200
PILOT_TEST_SIZE = 50  # pilot train = PILOT_SIZE - PILOT_TEST_SIZE = 150

# --- Record vocabulary -------------------------------------------------------
TYPES = ("idiom", "proverb")
SOURCES = ("llm_draft", "human_verified", "human_edited")

# --- Paths -------------------------------------------------------------------
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REVIEW_DIR = DATA_DIR / "review"
HUMAN_EVAL_DIR = DATA_DIR / "human_eval"
PILOT_DIR = DATA_DIR / "pilot"

CLEAN_PATH = INTERIM_DIR / "clean.jsonl"
DRAFTS_PATH = INTERIM_DIR / "drafts.jsonl"
TEST_UNVERIFIED_PATH = INTERIM_DIR / "test_unverified.jsonl"
SPOTCHECK_IDS_PATH = INTERIM_DIR / "spotcheck_ids.json"
TRAIN_PATH = PROCESSED_DIR / "train.jsonl"
VAL_PATH = PROCESSED_DIR / "val.jsonl"
TEST_PATH = PROCESSED_DIR / "test.jsonl"  # written by Person 4 after review
SPLIT_STATS_PATH = PROCESSED_DIR / "split_stats.json"

OUTPUTS_DIR = ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
RESULTS_DIR = OUTPUTS_DIR / "results"
ADAPTERS_DIR = OUTPUTS_DIR / "adapters"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# --- Raw dataset (Kaggle: emreokcular/turkish-idioms-and-proverbs) -----------
KAGGLE_DATASET = "emreokcular/turkish-idioms-and-proverbs"
RAW_CSV = None  # None = use the only/first *.csv in data/raw/

# Set any of these to a column name to override auto-detection in clean.py.
COLUMN_OVERRIDES = {
    "phrase": None,   # the Turkish idiom / proverb
    "meaning": None,  # the TDK meaning
    "type": None,     # Atasözü / Deyim
}

# --- LLM drafts --------------------------------------------------------------
DRAFT_MODEL = os.environ.get("DRAFT_MODEL", "")  # the team's exact GPT-6 Sol ID
DRAFT_WORKERS = 8
DRAFT_MAX_RETRIES = 6
