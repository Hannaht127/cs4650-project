"""Add newly drafted entries to the TRAIN set only (Person 1).

Use this after more drafts have been added to data/interim/drafts.jsonl. It keeps
val.jsonl, test_unverified.jsonl / test.jsonl and spotcheck_ids.json exactly as they are,
and appends the new entries to the end of train.jsonl (existing lines, including any
spot-check edits from Person 4, are not modified).

An entry is added only if its id is not already in train / val / test (verified or
unverified) / the spot-check list, and its word set has Jaccard < 0.8 with every val and
test item.

Usage:
    python -m src.data.extend_train [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter

from src import config
from src.data.split import drop_leaking
from src.io_utils import append_jsonl, read_jsonl


def select_new_train(drafts, train, heldout, spotcheck_ids, threshold=config.LEAKAGE_JACCARD):
    """Returns (new_train_entries, leakage_dropped)."""
    known = {r["id"] for r in train} | {r["id"] for r in heldout} | set(spotcheck_ids)
    candidates = sorted(
        (r for r in drafts if r.get("english_translation") and r["id"] not in known),
        key=lambda r: r["id"],
    )
    kept, dropped = drop_leaking(candidates, heldout, threshold)
    return [{**r, "source": "llm_draft"} for r in kept], dropped


def _load_if_exists(path):
    return read_jsonl(path) if path.exists() else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="report counts; write nothing")
    args = ap.parse_args(argv)

    drafts = read_jsonl(config.DRAFTS_PATH)
    train = read_jsonl(config.TRAIN_PATH)
    # Held-out = val + test (verified and unverified, so rejected test items never leak into train).
    heldout = (_load_if_exists(config.VAL_PATH) + _load_if_exists(config.TEST_UNVERIFIED_PATH)
               + _load_if_exists(config.TEST_PATH))
    seen, uniq = set(), []
    for r in heldout:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    spot = json.loads(config.SPOTCHECK_IDS_PATH.read_text(encoding="utf-8")) \
        if config.SPOTCHECK_IDS_PATH.exists() else []

    new, dropped = select_new_train(drafts, train, uniq, spot)
    c = Counter(r["type"] for r in new)
    print(f"drafts: {len(drafts)}, existing train: {len(train)}, held-out ids: {len(uniq)}")
    print(f"new training entries: {len(new)} (idiom {c.get('idiom', 0)}, proverb {c.get('proverb', 0)}); "
          f"leakage dropped: {len(dropped)}")
    if args.dry_run or not new:
        print("Nothing written." if args.dry_run else "Nothing to add.")
        return 0

    append_jsonl(config.TRAIN_PATH, new)
    if config.SPLIT_STATS_PATH.exists():
        stats = json.loads(config.SPLIT_STATS_PATH.read_text(encoding="utf-8"))
    else:
        stats = {}
    total = Counter(r["type"] for r in train + new)
    stats["train"] = {"total": len(train) + len(new), **{t: total.get(t, 0) for t in config.TYPES}}
    stats["train_extended_with"] = stats.get("train_extended_with", 0) + len(new)
    stats["leakage_dropped_from_train"] = stats.get("leakage_dropped_from_train", 0) + len(dropped)
    config.SPLIT_STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"train.jsonl now has {len(train) + len(new)} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
