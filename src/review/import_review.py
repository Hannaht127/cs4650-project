"""Import the filled-in review sheets (Person 4)."""

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

from src import config
from src.io_utils import read_jsonl, write_jsonl
from src.review.export_review import (COLUMNS, DECISIONS, REVIEW_SHEET, REVIEW_STATS_PATH,
                                      SPOTCHECK_REVIEW_PATH, TEST_REVIEW_PATH)

SOURCE_FOR = {"accept": "human_verified", "edit": "human_edited"}
REQUIRED = ("id", "decision", "final_translation", "final_meaning")


class ReviewError(Exception):
    pass


def clean_text(value) -> str:
    """Cell value -> NFC string with whitespace collapsed."""
    if value is None:
        return ""
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def read_sheet(path: Path) -> list:
    if not Path(path).exists():
        raise ReviewError(f"{path} not found (run src.review.export_review first)")
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[REVIEW_SHEET] if REVIEW_SHEET in wb.sheetnames else wb.worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [clean_text(h).lower() for h in next(rows, [])]
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise ReviewError(f"{path}: missing column(s) {missing}; header is {header}")
    out = []
    for n, values in enumerate(rows, start=2):
        row = {h: clean_text(v) for h, v in zip(header, values) if h}
        if any(row.values()):
            out.append((n, row))
    wb.close()
    return out


def validate(rows: list, expected: dict, label: str):
    """Check decisions against the expected records (id -> original record)."""
    errors, warnings, decisions, seen = [], [], {}, {}
    for n, row in rows:
        where = f"{label} row {n}"
        rid = row.get("id", "")
        if not rid:
            errors.append(f"{where}: id is empty")
            continue
        if rid not in expected:
            errors.append(f"{where}: id {rid} is not one of the expected ids")
            continue
        if rid in seen:
            errors.append(f"{where}: id {rid} is a duplicate of row {seen[rid]}")
            continue
        seen[rid] = n

        dec = row.get("decision", "").lower()
        ft, fm = row.get("final_translation", ""), row.get("final_meaning", "")
        if not dec:
            errors.append(f"{where} ({rid}): decision is empty")
            continue
        if dec not in DECISIONS:
            errors.append(f"{where} ({rid}): decision {row['decision']!r} is not one of {list(DECISIONS)}")
            continue
        if dec == "edit" and not ft:
            errors.append(f"{where} ({rid}): decision is edit but final_translation is empty")
            continue
        if dec == "accept" and (ft or fm):
            errors.append(f"{where} ({rid}): decision is accept but final_translation/final_meaning "
                          "is filled in; change the decision to edit or clear those cells")
            continue

        orig = expected[rid]
        if "turkish" in row and row["turkish"] != clean_text(orig.get("turkish")):
            warnings.append(f"{where} ({rid}): the turkish cell was changed; the original is kept")
        if dec == "edit" and ft == clean_text(orig.get("english_translation")) \
                and (not fm or fm == clean_text(orig.get("english_meaning"))):
            warnings.append(f"{where} ({rid}): edit is identical to the draft")
        if dec == "reject" and (ft or fm):
            warnings.append(f"{where} ({rid}): rejected, so final_translation/final_meaning are ignored")
        decisions[rid] = {**row, "decision": dec}

    for rid in sorted(set(expected) - set(seen)):
        errors.append(f"{label}: id {rid} is missing from the sheet")
    return decisions, errors, warnings


def apply_decision(rec: dict, row: dict):
    """Return the reviewed record, or None if rejected."""
    dec = row["decision"]
    if dec == "reject":
        return None
    out = {k: rec[k] for k in rec}
    if dec == "edit":
        out["english_translation"] = row["final_translation"]
        if row.get("final_meaning"):
            out["english_meaning"] = row["final_meaning"]
    out["source"] = SOURCE_FOR[dec]
    return out


def build_test(test_unverified: list, decisions: dict) -> list:
    out = []
    for rec in test_unverified:
        new = apply_decision(rec, decisions[rec["id"]])
        if new is not None:
            out.append(new)
    return out


def update_train(train: list, decisions: dict, originals: dict) -> list:
    """Apply spot-check decisions to train in place."""
    present = {r["id"] for r in train}
    gone = [i for i, d in decisions.items() if d["decision"] != "reject" and i not in present]
    if gone:
        raise ReviewError(
            f"{len(gone)} spot-check item(s) marked accept/edit are no longer in train.jsonl "
            f"(rejected in an earlier import?): {sorted(gone)[:5]}. Restore it with "
            "`git checkout -- data/processed/train.jsonl` and import again.")
    out = []
    for rec in train:
        if rec["id"] in decisions:
            new = apply_decision(originals.get(rec["id"], rec), decisions[rec["id"]])
            if new is not None:
                out.append(new)
        else:
            out.append(rec)
    return out


def summarize(decisions: dict, records: dict) -> dict:
    c = Counter(d["decision"] for d in decisions.values())
    by_type = {}
    for t in config.TYPES:
        ct = Counter(d["decision"] for i, d in decisions.items() if records[i].get("type") == t)
        by_type[t] = {k: ct.get(k, 0) for k in DECISIONS}
    judged = c.get("accept", 0) + c.get("edit", 0)
    return {
        "total": len(decisions),
        **{k: c.get(k, 0) for k in DECISIONS},
        "by_type": by_type,
        "draft_accept_rate": round(c.get("accept", 0) / judged, 4) if judged else None,
    }


def _merge_counts(a: dict, b: dict) -> dict:
    out = summarize({}, {})
    for s in (a, b):
        for k in ("total", *DECISIONS):
            out[k] += s[k]
        for t in config.TYPES:
            for k in DECISIONS:
                out["by_type"][t][k] += s["by_type"][t][k]
    judged = out["accept"] + out["edit"]
    out["draft_accept_rate"] = round(out["accept"] / judged, 4) if judged else None
    return out


def _report(label, errors, warnings) -> None:
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    if errors:
        print(f"{label}: {len(errors)} error(s)", file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["test", "spotcheck"], help="import just one sheet")
    ap.add_argument("--check", action="store_true", help="validate and print counts; write nothing")
    ap.add_argument("--test-sheet", type=Path, default=TEST_REVIEW_PATH)
    ap.add_argument("--spotcheck-sheet", type=Path, default=SPOTCHECK_REVIEW_PATH)
    args = ap.parse_args(argv)
    do_test = args.only in (None, "test")
    do_spot = args.only in (None, "spotcheck")

    failed = False
    stats = json.loads(REVIEW_STATS_PATH.read_text(encoding="utf-8")) if REVIEW_STATS_PATH.exists() else {}
    try:
        if do_test:
            test_unverified = read_jsonl(config.TEST_UNVERIFIED_PATH)
            test_by_id = {r["id"]: r for r in test_unverified}
            test_dec, errs, warns = validate(read_sheet(args.test_sheet), test_by_id, "test_review")
            _report("test_review", errs, warns)
            failed |= bool(errs)
        if do_spot:
            spot_ids = json.loads(Path(config.SPOTCHECK_IDS_PATH).read_text(encoding="utf-8"))
            drafts = {r["id"]: r for r in read_jsonl(config.DRAFTS_PATH)}
            train = read_jsonl(config.TRAIN_PATH)
            train_by_id = {r["id"]: r for r in train}
            spot_orig = {}
            for i in spot_ids:
                base = drafts.get(i) or train_by_id.get(i)
                if base is None:
                    raise ReviewError(f"spot-check id {i} is in neither drafts.jsonl nor train.jsonl")
                spot_orig[i] = {**base, "source": "llm_draft"}
            spot_dec, errs, warns = validate(read_sheet(args.spotcheck_sheet), spot_orig, "spotcheck_review")
            _report("spotcheck_review", errs, warns)
            failed |= bool(errs)
        if failed:
            print("Nothing written. Fix the rows above and run again.", file=sys.stderr)
            return 1

        new_test = build_test(test_unverified, test_dec) if do_test else None
        new_train = update_train(train, spot_dec, spot_orig) if do_spot else None
    except ReviewError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if do_test:
        stats["test"] = summarize(test_dec, test_by_id)
        stats["test"]["written"] = len(new_test)
    if do_spot:
        stats["spotcheck"] = summarize(spot_dec, spot_orig)
        stats["spotcheck"]["train_before"] = len(train)
        stats["spotcheck"]["train_after"] = len(new_train)
    if "test" in stats and "spotcheck" in stats:
        stats["overall"] = _merge_counts(stats["test"], stats["spotcheck"])
    print(json.dumps({k: v for k, v in stats.items() if k in ("test", "spotcheck", "overall")},
                     indent=2, ensure_ascii=False))

    if args.check:
        print("--check: nothing written.")
        return 0
    if do_test:
        write_jsonl(config.TEST_PATH, new_test)
        print(f"wrote {config.TEST_PATH.relative_to(config.ROOT)} ({len(new_test)} items)")
    if do_spot:
        write_jsonl(config.TRAIN_PATH, new_train)
        print(f"updated {config.TRAIN_PATH.relative_to(config.ROOT)} "
              f"({len(train)} -> {len(new_train)} items)")
    REVIEW_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REVIEW_STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {REVIEW_STATS_PATH.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
