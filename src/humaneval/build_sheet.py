"""Build the blind human-evaluation sheet."""

import argparse
import json
import random
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from src import config
from src.io_utils import read_jsonl

SHEET_PATH = config.HUMAN_EVAL_DIR / "sheet.xlsx"
KEY_PATH = config.HUMAN_EVAL_DIR / "key.json"
RATING_SHEET = "Ratings"
RUBRIC_SHEET = "Rubric"
N_REPEATS = 20

ERROR_TYPES = ("none", "literal", "partial_meaning", "wrong_meaning", "untranslated",
               "extra_content", "other")
PREFERENCES = ("A", "B", "tie")
SCALE = ("1", "2", "3", "4", "5")
YES_NO = ("yes", "no")

INFO_COLUMNS = ["row_id", "turkish", "tdk_meaning", "output_A", "output_B"]
RATING_COLUMNS = ["adequacy_A", "fluency_A", "literal_A", "error_type_A",
                  "adequacy_B", "fluency_B", "literal_B", "error_type_B",
                  "preference", "comment"]
COLUMNS = INFO_COLUMNS + RATING_COLUMNS
DROPDOWNS = {
    "adequacy_A": SCALE, "fluency_A": SCALE, "literal_A": YES_NO, "error_type_A": ERROR_TYPES,
    "adequacy_B": SCALE, "fluency_B": SCALE, "literal_B": YES_NO, "error_type_B": ERROR_TYPES,
    "preference": PREFERENCES,
}
WIDTHS = {"row_id": 8, "turkish": 28, "tdk_meaning": 42, "output_A": 36, "output_B": 36,
          "adequacy_A": 10, "fluency_A": 9, "literal_A": 8, "error_type_A": 15,
          "adequacy_B": 10, "fluency_B": 9, "literal_B": 8, "error_type_B": 15,
          "preference": 11, "comment": 30}
EMPTY_OUTPUT = "(empty output)"

RUBRIC = [
    ("Adequacy (1-5)", "How much of the figurative meaning (see tdk_meaning) does the output convey?"),
    ("5", "All of the meaning; a native speaker would understand exactly what the Turkish says."),
    ("4", "Most of the meaning; a small nuance is lost or added."),
    ("3", "About half; the core idea is there but important parts are missing or off."),
    ("2", "Little of the meaning; only a loose connection to the Turkish."),
    ("1", "None; wrong meaning, untranslated, or empty."),
    ("", ""),
    ("Fluency (1-5)", "How natural is the English, judged on its own (ignore whether it is correct)?"),
    ("5", "Natural English a native speaker would say or write."),
    ("4", "Good English with a minor awkwardness."),
    ("3", "Understandable but clearly non-native or stiff."),
    ("2", "Awkward; hard to read."),
    ("1", "Not English / broken / empty."),
    ("", ""),
    ("Literal (yes/no)", "yes = a word-for-word rendering of the Turkish images instead of their "
                         "meaning (e.g. 'to put one's foot on the gas' for 'gaza basmak'), even if "
                         "a reader could guess the meaning."),
    ("", ""),
    ("Error type", "The main problem with the output (pick one):"),
    ("none", "No real problem."),
    ("literal", "Too literal; the figurative meaning is lost."),
    ("partial_meaning", "Part of the meaning is right, part is missing or wrong."),
    ("wrong_meaning", "Fluent but means something else."),
    ("untranslated", "Left in Turkish, copied, or empty."),
    ("extra_content", "Adds explanations, alternatives or text beyond a translation."),
    ("other", "Anything else (explain in comment)."),
    ("", ""),
    ("Preference", "Which output is the better translation overall? Use tie only if they are "
                   "equally good or equally bad."),
    ("", ""),
    ("Process", "Rate every row. Judge A and B independently first, then choose a preference. "
                "Some items appear twice; rate each row on its own without searching for the "
                "other copy. Do not open key.json until every row is rated."),
]


def load_predictions(path: Path) -> dict:
    return {r["id"]: r for r in read_jsonl(path)}


def display(pred_rec: dict) -> str:
    text = (pred_rec.get("prediction") or "").strip()
    return text if text else EMPTY_OUTPUT


def make_rows(test: list, preds: dict, systems: tuple, n_repeats: int = N_REPEATS,
              seed: int = config.SEED):
    """Build the blinded rows and the key."""
    missing = {s: [r["id"] for r in test if r["id"] not in preds[s]] for s in systems}
    missing = {s: ids for s, ids in missing.items() if ids}
    if missing:
        raise ValueError("; ".join(f"{s} has no prediction for {len(ids)} test ids, e.g. {ids[:3]}"
                                   for s, ids in missing.items()))
    if n_repeats > len(test):
        raise ValueError(f"cannot repeat {n_repeats} of {len(test)} items")

    rng = random.Random(seed)
    base = []
    for r in test:
        a, b = systems if rng.random() < 0.5 else systems[::-1]
        base.append({"id": r["id"], "A": a, "B": b, "repeat": False})
    repeats = [{"id": x["id"], "A": x["B"], "B": x["A"], "repeat": True}
               for x in rng.sample(base, n_repeats)]
    entries = base + repeats
    rng.shuffle(entries)

    by_id = {r["id"]: r for r in test}
    rows, key, first_row = [], {}, {}
    for n, e in enumerate(entries, 1):
        row_id = f"R{n:03d}"
        if not e["repeat"]:
            first_row[e["id"]] = row_id
        rec = by_id[e["id"]]
        rows.append({
            "row_id": row_id,
            "turkish": rec["turkish"],
            "tdk_meaning": rec.get("tdk_meaning", ""),
            "output_A": display(preds[e["A"]][e["id"]]),
            "output_B": display(preds[e["B"]][e["id"]]),
        })
        key[row_id] = {"id": e["id"], "A": e["A"], "B": e["B"], "repeat": e["repeat"]}
    for row_id, k in key.items():
        k["repeat_of"] = first_row[k["id"]] if k.pop("repeat") else None
    return rows, key


def build_workbook(rows: list) -> Workbook:
    wb = Workbook()
    ws = wb.active
    ws.title = RATING_SHEET
    ws.append(COLUMNS)
    head_fill = PatternFill("solid", fgColor="DDDDDD")
    a_fill = PatternFill("solid", fgColor="E3EEFB")
    b_fill = PatternFill("solid", fgColor="FBEDE3")
    p_fill = PatternFill("solid", fgColor="FFF6D5")
    wrap = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = head_fill
        cell.alignment = wrap

    for r in rows:
        ws.append([r.get(c) for c in COLUMNS])
        for j, col in enumerate(COLUMNS, 1):
            cell = ws.cell(row=ws.max_row, column=j)
            cell.alignment = wrap
            if col.endswith("_A"):
                cell.fill = a_fill
            elif col.endswith("_B"):
                cell.fill = b_fill
            elif col in ("preference", "comment"):
                cell.fill = p_fill

    last = max(ws.max_row, 2)
    for j, col in enumerate(COLUMNS, 1):
        letter = ws.cell(row=1, column=j).column_letter
        ws.column_dimensions[letter].width = WIDTHS[col]
        if col in DROPDOWNS:
            dv = DataValidation(type="list", formula1='"' + ",".join(DROPDOWNS[col]) + '"',
                                allow_blank=True, showErrorMessage=True,
                                errorTitle=f"Invalid {col}",
                                error="Choose one of: " + ", ".join(DROPDOWNS[col]))
            dv.add(f"{letter}2:{letter}{last}")
            ws.add_data_validation(dv)
    ws.freeze_panes = "B2"

    g = wb.create_sheet(RUBRIC_SHEET)
    g.append(["Human evaluation rubric"])
    g["A1"].font = Font(bold=True, size=13)
    g.append([])
    for a, b in RUBRIC:
        g.append([a, b])
        if a and not a.isdigit() and a not in ERROR_TYPES:
            for cell in g[g.max_row]:
                cell.font = Font(bold=True)
    for row in g.iter_rows(min_row=3):
        for cell in row:
            cell.alignment = wrap
    g.column_dimensions["A"].width = 18
    g.column_dimensions["B"].width = 100
    return wb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--finetuned", default="lora_best")
    ap.add_argument("--split", default="test")
    ap.add_argument("--test", type=Path, default=config.TEST_PATH, help="verified test set")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet and key")
    args = ap.parse_args(argv)

    existing = [p for p in (SHEET_PATH, KEY_PATH) if p.exists()]
    if existing and not args.force:
        for p in existing:
            print(f"ERROR: {p.relative_to(config.ROOT)} already exists (it may hold your ratings). "
                  "Use --force to overwrite.", file=sys.stderr)
        return 1
    if not args.test.exists():
        print(f"ERROR: {args.test} not found (run src.review.import_review first)", file=sys.stderr)
        return 1

    systems = (args.baseline, args.finetuned)
    preds = {}
    for s in systems:
        p = config.PREDICTIONS_DIR / f"{s}_{args.split}.jsonl"
        if not p.exists():
            print(f"ERROR: {p.relative_to(config.ROOT)} not found", file=sys.stderr)
            return 1
        preds[s] = load_predictions(p)

    test = read_jsonl(args.test)
    try:
        rows, key = make_rows(test, preds, systems)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    config.HUMAN_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    build_workbook(rows).save(SHEET_PATH)
    KEY_PATH.write_text(json.dumps({
        "seed": config.SEED,
        "split": args.split,
        "systems": {"baseline": args.baseline, "finetuned": args.finetuned},
        "n_items": len(test),
        "n_repeats": N_REPEATS,
        "rows": key,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n_same = sum(r["output_A"] == r["output_B"] for r in rows)
    print(f"wrote {SHEET_PATH.relative_to(config.ROOT)} ({len(rows)} rows: {len(test)} items + "
          f"{N_REPEATS} repeats; {n_same} rows have identical A and B outputs)")
    print(f"wrote {KEY_PATH.relative_to(config.ROOT)} -- do not open it until rating is done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
