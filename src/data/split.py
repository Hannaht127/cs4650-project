"""Stratified train/val/test split with a leakage check (Person 1).

Usage:
    python -m src.data.split
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict

from src import config
from src.data.clean import dedupe_key
from src.io_utils import read_jsonl, write_jsonl


def _quotas(counts: dict, n: int) -> dict:
    """Allocate n items across types proportionally (largest remainder)."""
    total = sum(counts.values())
    if n > total:
        raise ValueError(f"Cannot take {n} items from {total}")
    raw = {t: n * c / total for t, c in counts.items()}
    quota = {t: int(v) for t, v in raw.items()}
    leftover = n - sum(quota.values())
    for t in sorted(raw, key=lambda t: (-(raw[t] - quota[t]), t))[:leftover]:
        quota[t] += 1
    for t, q in quota.items():
        if q > counts[t]:
            raise ValueError(f"Type {t!r} has only {counts[t]} items but needs {q}")
    return quota


def stratified_take(records: list, n: int, seed: int = config.SEED):
    """Take n records stratified by type. Returns (taken, rest), each sorted by id."""
    by_type = defaultdict(list)
    for r in sorted(records, key=lambda r: r["id"]):
        by_type[r["type"]].append(r)
    quota = _quotas({t: len(v) for t, v in by_type.items()}, n)
    rng = random.Random(seed)
    taken, rest = [], []
    for t in sorted(by_type):
        items = by_type[t][:]
        rng.shuffle(items)
        taken += items[: quota[t]]
        rest += items[quota[t]:]
    key = lambda r: r["id"]  # noqa: E731
    return sorted(taken, key=key), sorted(rest, key=key)


def stratified_split(records: list, test_n: int, val_n: int, seed: int = config.SEED):
    """Returns (train, val, test)."""
    test, rest = stratified_take(records, test_n, seed)
    val, train = stratified_take(rest, val_n, seed)
    return train, val, test


def word_set(text: str) -> frozenset:
    return frozenset(dedupe_key(text).split())


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def drop_leaking(train: list, heldout: list, threshold: float = config.LEAKAGE_JACCARD):
    """Drop train items whose word set has Jaccard >= threshold with any held-out item."""
    held_sets = [word_set(r["turkish"]) for r in heldout]
    kept, dropped = [], []
    for r in train:
        ws = word_set(r["turkish"])
        if any(jaccard(ws, h) >= threshold for h in held_sets):
            dropped.append(r)
        else:
            kept.append(r)
    return kept, dropped


def sample_spotcheck(train: list, k: int = config.SPOTCHECK_SIZE, seed: int = config.SEED) -> list:
    ids = sorted(r["id"] for r in train)
    return sorted(random.Random(seed).sample(ids, min(k, len(ids))))


def _counts(records: list) -> dict:
    c = Counter(r["type"] for r in records)
    return {"total": len(records), **{t: c.get(t, 0) for t in config.TYPES}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drafts", default=config.DRAFTS_PATH)
    args = ap.parse_args(argv)

    drafts = [r for r in read_jsonl(args.drafts) if r.get("english_translation")]
    clean_n = len(read_jsonl(config.CLEAN_PATH)) if config.CLEAN_PATH.exists() else None
    if clean_n is not None and len(drafts) < clean_n:
        print(f"WARNING: only {len(drafts)} of {clean_n} clean entries have drafts. "
              "Finish src/data/draft_translations.py before the real split.", file=sys.stderr)
    for r in drafts:
        r["source"] = "llm_draft"

    train, val, test = stratified_split(drafts, config.TEST_SIZE, config.VAL_SIZE)
    n_before = len(train)
    train, dropped = drop_leaking(train, test + val)
    print(f"Leakage check: dropped {len(dropped)} of {n_before} train items (Jaccard >= {config.LEAKAGE_JACCARD})")

    write_jsonl(config.TRAIN_PATH, train)
    write_jsonl(config.VAL_PATH, val)
    write_jsonl(config.TEST_UNVERIFIED_PATH, test)

    spot = sample_spotcheck(train)
    config.SPOTCHECK_IDS_PATH.write_text(json.dumps(spot, indent=2) + "\n", encoding="utf-8")

    stats = {
        "seed": config.SEED,
        "train": _counts(train),
        "val": _counts(val),
        "test": _counts(test),
        "leakage_dropped_from_train": len(dropped),
        "spotcheck_ids": len(spot),
    }
    config.SPLIT_STATS_PATH.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
