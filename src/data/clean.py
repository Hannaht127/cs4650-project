"""Clean the raw Kaggle CSV into data/interim/clean.jsonl (Person 1).

Usage:
    python -m src.data.clean [--download] [--input data/raw/file.csv]
"""

import argparse
import html
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from src import config
from src.io_utils import write_jsonl

TAG_RE = re.compile(r"<[^>]*>")
WS_RE = re.compile(r"\s+")

# Lowercased (Turkish-aware) raw type labels -> canonical type
TYPE_MAP = {
    "atasözü": "proverb",
    "atasozu": "proverb",
    "proverb": "proverb",
    "deyim": "idiom",
    "idiom": "idiom",
}

PHRASE_HINTS = ("deyim", "atasöz", "atasoz", "phrase", "idiom", "proverb", "turkish", "text", "söz", "soz")
MEANING_HINTS = ("anlam", "meaning", "açıklama", "aciklama", "definition", "tdk")


# --- Text helpers ------------------------------------------------------------
def normalize_text(value) -> str:
    """NFC, strip HTML tags, unescape entities, collapse whitespace."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    s = TAG_RE.sub(" ", str(value))
    s = html.unescape(s)
    s = unicodedata.normalize("NFC", s)
    return WS_RE.sub(" ", s).strip()


def turkish_lower(s: str) -> str:
    """Turkish-aware lowercase: I -> ı, İ -> i, then lower()."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def dedupe_key(s: str) -> str:
    """Turkish lowercase, punctuation/symbols stripped, whitespace collapsed."""
    s = turkish_lower(unicodedata.normalize("NFC", s))
    s = "".join(ch for ch in s if unicodedata.category(ch)[0] not in ("P", "S"))
    return WS_RE.sub(" ", s).strip()


# --- Column detection --------------------------------------------------------
def _is_type_column(series: pd.Series) -> bool:
    vals = [turkish_lower(normalize_text(v)) for v in series.dropna()]
    vals = [v for v in vals if v]
    return bool(vals) and sum(v in TYPE_MAP for v in vals) / len(vals) >= 0.8


def _is_numeric_like(series: pd.Series) -> bool:
    """True for ID/number columns (even when read as text)."""
    vals = [normalize_text(v) for v in series.dropna()]
    vals = [v for v in vals if v]
    return bool(vals) and all(v.replace(".", "", 1).isdigit() for v in vals)


def _mean_len(series: pd.Series) -> float:
    vals = [normalize_text(v) for v in series.dropna()]
    return sum(len(v) for v in vals) / max(len(vals), 1)


def _by_hint(columns, hints):
    for hint in hints:
        for c in columns:
            if hint in turkish_lower(str(c)):
                return c
    return None


def detect_columns(df: pd.DataFrame, overrides=None) -> dict:
    """Return {"phrase", "meaning", "type"} column names (overrides win)."""
    cols = {k: v for k, v in (overrides or {}).items() if v}
    for k, v in cols.items():
        if v not in df.columns:
            raise KeyError(f"Override {k}={v!r} is not a column. Columns: {list(df.columns)}")

    def free():
        used = set(cols.values())
        return [c for c in df.columns if c not in used and not pd.api.types.is_numeric_dtype(df[c])
                and not _is_numeric_like(df[c])]

    if "type" not in cols:
        for c in free():
            if _is_type_column(df[c]):
                cols["type"] = c
                break
    if "meaning" not in cols:
        c = _by_hint(free(), MEANING_HINTS)
        if c is not None:
            cols["meaning"] = c
    if "phrase" not in cols:
        c = _by_hint(free(), PHRASE_HINTS)
        if c is not None:
            cols["phrase"] = c
    # Fallback by length: phrases are short, meanings are long.
    rest = sorted(free(), key=lambda c: _mean_len(df[c]))
    if "phrase" not in cols and rest:
        cols["phrase"] = rest[0]
        rest = rest[1:]
    if "meaning" not in cols and rest:
        cols["meaning"] = rest[-1]

    missing = [k for k in ("phrase", "meaning", "type") if k not in cols]
    if missing:
        raise ValueError(
            f"Could not detect column(s) {missing}. Columns: {list(df.columns)}. "
            "Set COLUMN_OVERRIDES in src/config.py."
        )
    return cols


# --- Cleaning ----------------------------------------------------------------
def clean_frame(df: pd.DataFrame, cols: dict):
    """Return (records, stats) for a raw DataFrame."""
    stats = {"raw_rows": len(df), "empty_dropped": 0, "unknown_type_dropped": 0,
             "duplicates_removed": 0, "missing_meaning_kept": 0}
    seen = set()
    records = []
    for phrase, meaning, typ in zip(df[cols["phrase"]], df[cols["meaning"]], df[cols["type"]]):
        turkish = normalize_text(phrase)
        tdk = normalize_text(meaning)
        raw_type = turkish_lower(normalize_text(typ))
        if not turkish:
            stats["empty_dropped"] += 1
            continue
        if raw_type not in TYPE_MAP:
            stats["unknown_type_dropped"] += 1
            continue
        key = dedupe_key(turkish)
        if not key or key in seen:
            if not key:
                stats["empty_dropped"] += 1
            else:
                stats["duplicates_removed"] += 1
            continue
        seen.add(key)
        if not tdk:
            stats["missing_meaning_kept"] += 1
        records.append({"turkish": turkish, "tdk_meaning": tdk, "type": TYPE_MAP[raw_type]})
    for i, rec in enumerate(records, 1):
        rec["id"] = f"tr-{i:05d}"
    # Put id first for readability.
    records = [{"id": r["id"], "turkish": r["turkish"], "tdk_meaning": r["tdk_meaning"], "type": r["type"]}
               for r in records]
    return records, stats


def read_raw(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp1254"):
        try:
            return pd.read_csv(path, encoding=enc, sep=None, engine="python", dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path} as UTF-8 or CP1254")


def find_raw_csv() -> Path:
    if config.RAW_CSV:
        return Path(config.RAW_CSV)
    csvs = sorted(config.RAW_DIR.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No CSV in {config.RAW_DIR}. Run with --download, or:\n"
            f"  kaggle datasets download -d {config.KAGGLE_DATASET} -p data/raw --unzip"
        )
    return csvs[0]


def download() -> None:
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", config.KAGGLE_DATASET,
         "-p", str(config.RAW_DIR), "--unzip"],
        check=True,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true", help="download the dataset with the kaggle CLI first")
    ap.add_argument("--input", type=Path, help="raw CSV (default: the CSV in data/raw/)")
    ap.add_argument("--output", type=Path, default=config.CLEAN_PATH)
    args = ap.parse_args(argv)

    if args.download:
        download()
    path = args.input or find_raw_csv()
    df = read_raw(path)
    print(f"Read {path} ({len(df)} rows)")
    print(f"Column names: {list(df.columns)}")

    cols = detect_columns(df, config.COLUMN_OVERRIDES)
    print(f"Using columns: phrase={cols['phrase']!r}, meaning={cols['meaning']!r}, type={cols['type']!r}")

    records, stats = clean_frame(df, cols)
    n = write_jsonl(args.output, records)

    print("Counts:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  written: {n} -> {args.output}")
    for t in config.TYPES:
        print(f"    {t}: {sum(r['type'] == t for r in records)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
