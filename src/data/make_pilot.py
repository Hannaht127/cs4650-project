"""Write the pilot set so Persons 2-4 can start early (Person 1).

Takes ~200 drafted entries, stratified by type, and writes
data/pilot/pilot_train.jsonl (150) and data/pilot/pilot_test.jsonl (50).

Usage:
    python -m src.data.make_pilot
"""

import argparse
import sys

from src import config
from src.data.split import stratified_take
from src.io_utils import read_jsonl, write_jsonl


def make_pilot(drafts: list, size: int, test_size: int, seed: int = config.SEED):
    """Returns (pilot_train, pilot_test)."""
    size = min(size, len(drafts))
    pilot, _ = stratified_take(drafts, size, seed)
    pilot_test, pilot_train = stratified_take(pilot, min(test_size, len(pilot)), seed)
    return pilot_train, pilot_test


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drafts", default=config.DRAFTS_PATH)
    args = ap.parse_args(argv)

    drafts = [r for r in read_jsonl(args.drafts) if r.get("english_translation")]
    if len(drafts) < config.PILOT_SIZE:
        print(f"WARNING: only {len(drafts)} drafts (wanted {config.PILOT_SIZE}); pilot will be smaller.",
              file=sys.stderr)
    train, test = make_pilot(drafts, config.PILOT_SIZE, config.PILOT_TEST_SIZE)
    write_jsonl(config.PILOT_DIR / "pilot_train.jsonl", train)
    write_jsonl(config.PILOT_DIR / "pilot_test.jsonl", test)
    print(f"pilot_train: {len(train)}, pilot_test: {len(test)} -> {config.PILOT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
