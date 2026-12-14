"""Export the LLM drafts to Excel review sheets (Person 4)."""

import argparse
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from src import config
from src.io_utils import read_jsonl

TEST_REVIEW_PATH = config.REVIEW_DIR / "test_review.xlsx"
SPOTCHECK_REVIEW_PATH = config.REVIEW_DIR / "spotcheck_review.xlsx"
REVIEW_STATS_PATH = config.REVIEW_DIR / "review_stats.json"

REVIEW_SHEET = "Review"
GUIDELINES_SHEET = "Guidelines"
COLUMNS = ["id", "type", "turkish", "tdk_meaning", "draft_translation", "draft_meaning",
           "decision", "final_translation", "final_meaning", "notes"]
DECISIONS = ("accept", "edit", "reject")
EDITABLE = {"decision", "final_translation", "final_meaning", "notes"}
WIDTHS = {"id": 11, "type": 9, "turkish": 30, "tdk_meaning": 45, "draft_translation": 35,
          "draft_meaning": 40, "decision": 11, "final_translation": 35, "final_meaning": 40,
          "notes": 30}

GUIDELINES = [
    ("Decision", "When to use it"),
    ("accept", "The draft conveys the figurative meaning naturally. Leave final_translation "
               "and final_meaning empty."),
    ("edit", "The Turkish entry is fine but the draft translation is wrong or unnatural. Write "
             "the correct English in final_translation (required). Fill final_meaning only if "
             "the draft meaning is also wrong; otherwise leave it empty and the draft meaning is kept."),
    ("reject", "Only if the Turkish entry itself is broken (garbled, not an idiom/proverb, "
               "unusable TDK meaning). Rejected items are dropped from the data."),
    ("", ""),
    ("Tips", ""),
    ("", "Prefer a real English idiom or proverb with the same meaning when one exists; "
         "otherwise a fluent, non-literal translation that keeps the meaning."),
    ("", "A word-for-word translation that loses the figurative meaning is an edit."),
    ("", "If only the meaning is wrong, choose edit and copy the draft translation into "
         "final_translation."),
    ("", "Use notes for anything unusual; it is kept for the report but not used in the data."),
    ("", "Do not change id, type, turkish or the draft columns, and do not add or delete rows."),
]


def to_row(rec: dict) -> dict:
    """Map a data record to a review-sheet row."""
    return {
        "id": rec["id"],
        "type": rec.get("type", ""),
        "turkish": rec.get("turkish", ""),
        "tdk_meaning": rec.get("tdk_meaning", ""),
        "draft_translation": rec.get("english_translation", ""),
        "draft_meaning": rec.get("english_meaning", ""),
        "decision": None,
        "final_translation": None,
        "final_meaning": None,
        "notes": None,
    }


def select_spotcheck(train: list, ids: list) -> list:
    """Return the train records for the spot-check ids, in id order."""
    by_id = {r["id"]: r for r in train}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} spot-check ids are not in train.jsonl, e.g. {missing[:5]}")
    return [by_id[i] for i in sorted(ids)]


def build_workbook(records: list, title: str) -> Workbook:
    wb = Workbook()
    ws = wb.active
    ws.title = REVIEW_SHEET
    ws.append(COLUMNS)

    header_fill = PatternFill("solid", fgColor="DDDDDD")
    edit_fill = PatternFill("solid", fgColor="FFF6D5")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    wrap = Alignment(wrap_text=True, vertical="top")
    for rec in records:
        row = to_row(rec)
        ws.append([row[c] for c in COLUMNS])
        for j, col in enumerate(COLUMNS, 1):
            cell = ws.cell(row=ws.max_row, column=j)
            cell.alignment = wrap
            if col in EDITABLE:
                cell.fill = edit_fill

    for j, col in enumerate(COLUMNS, 1):
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = WIDTHS[col]
    ws.freeze_panes = "A2"
    last = max(ws.max_row, 2)
    ws.auto_filter.ref = f"A1:{ws.cell(row=1, column=len(COLUMNS)).column_letter}{last}"

    dcol = ws.cell(row=1, column=COLUMNS.index("decision") + 1).column_letter
    dv = DataValidation(type="list", formula1='"' + ",".join(DECISIONS) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Invalid decision",
                        error="Choose accept, edit or reject.")
    dv.add(f"{dcol}2:{dcol}{last}")
    ws.add_data_validation(dv)

    g = wb.create_sheet(GUIDELINES_SHEET)
    g.append([title])
    g["A1"].font = Font(bold=True, size=13)
    g.append([])
    for a, b in GUIDELINES:
        g.append([a, b])
    for row in g.iter_rows(min_row=3):
        for cell in row:
            cell.alignment = wrap
        if row[0].value in ("Decision", "Tips"):
            for cell in row:
                cell.font = Font(bold=True)
    g.column_dimensions["A"].width = 12
    g.column_dimensions["B"].width = 100
    return wb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing review workbooks")
    args = ap.parse_args(argv)

    test = read_jsonl(config.TEST_UNVERIFIED_PATH)
    ids = json.loads(Path(config.SPOTCHECK_IDS_PATH).read_text(encoding="utf-8"))
    spot = select_spotcheck(read_jsonl(config.TRAIN_PATH), ids)

    jobs = [(TEST_REVIEW_PATH, test, "Test set review"),
            (SPOTCHECK_REVIEW_PATH, spot, "Training spot-check review")]
    existing = [p for p, _, _ in jobs if p.exists()]
    if existing and not args.force:
        for p in existing:
            print(f"ERROR: {p.relative_to(config.ROOT)} already exists (it may hold your review). "
                  "Use --force to overwrite.", file=sys.stderr)
        return 1

    config.REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for path, recs, title in jobs:
        build_workbook(recs, title).save(path)
        print(f"wrote {path.relative_to(config.ROOT)} ({len(recs)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
