"""Draft English translations with the OpenAI API (Person 1).

Resumable: appends to data/interim/drafts.jsonl and skips IDs already done.
Commit drafts.jsonl afterwards, because regenerating it costs money.

Usage:
    python -m src.data.draft_translations [--limit N] [--dry-run]
"""

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src import config
from src.io_utils import append_jsonl, read_jsonl

SYSTEM_PROMPT = (
    "You are an expert Turkish-to-English translator who specializes in idioms and proverbs. "
    "You always reply with a single JSON object and nothing else."
)

USER_TEMPLATE = (
    "Turkish {kind}: {turkish}\n"
    "TDK meaning (Turkish): {meaning}\n"
    "\n"
    "Return a JSON object with exactly these keys:\n"
    '  "translation": a natural English translation of the {kind}. If an English idiom or proverb '
    "with the same meaning exists, use it; otherwise give a fluent, non-literal translation that "
    "preserves the meaning.\n"
    '  "meaning": the meaning in one English sentence.\n'
    '  "has_english_equivalent": true if "translation" is an established English idiom or proverb, '
    "otherwise false."
)

# Errors that retrying cannot fix.
FATAL_ERRORS = {"AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"}


class FatalDraftError(RuntimeError):
    pass


def build_request_messages(entry: dict) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(
            kind=entry["type"],
            turkish=entry["turkish"],
            meaning=entry.get("tdk_meaning") or "(not available)",
        )},
    ]


def parse_response(text: str) -> dict:
    """Parse the model's JSON; returns {translation, meaning, has_english_equivalent}."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("response is not a JSON object")
    translation = str(data.get("translation", "")).strip()
    meaning = str(data.get("meaning", "")).strip()
    if not translation or not meaning:
        raise ValueError("response is missing translation or meaning")
    return {
        "translation": translation,
        "meaning": meaning,
        "has_english_equivalent": bool(data.get("has_english_equivalent", False)),
    }


def make_record(entry: dict, parsed: dict) -> dict:
    """Data record in the shared format."""
    return {
        "id": entry["id"],
        "turkish": entry["turkish"],
        "tdk_meaning": entry.get("tdk_meaning", ""),
        "type": entry["type"],
        "english_translation": parsed["translation"],
        "english_meaning": parsed["meaning"],
        "source": "llm_draft",
    }


def draft_one(client, model: str, entry: dict, max_retries: int) -> dict:
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=build_request_messages(entry),
                response_format={"type": "json_object"},
            )
            return make_record(entry, parse_response(resp.choices[0].message.content))
        except Exception as e:  # noqa: BLE001 - retry on anything transient
            if type(e).__name__ in FATAL_ERRORS:
                raise FatalDraftError(f"{type(e).__name__}: {e}") from e
            last_err = e
            time.sleep(min(2 ** attempt, 60) + random.random())
    raise RuntimeError(f"{entry['id']}: gave up after {max_retries} attempts ({last_err})")


def pending_entries(clean: list, done_ids: set, seed: int = config.SEED) -> list:
    """Entries still to draft, in a fixed shuffled order so any prefix is a random sample
    (useful for --limit and for the pilot set)."""
    order = sorted(clean, key=lambda r: r["id"])
    random.Random(seed).shuffle(order)
    return [e for e in order if e["id"] not in done_ids]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, help="draft at most N entries this run")
    ap.add_argument("--dry-run", action="store_true", help="show what would be sent; make no API calls")
    ap.add_argument("--input", type=Path, default=config.CLEAN_PATH)
    ap.add_argument("--output", type=Path, default=config.DRAFTS_PATH)
    args = ap.parse_args(argv)

    clean = read_jsonl(args.input)
    done = {r["id"] for r in read_jsonl(args.output)} if args.output.exists() else set()
    todo = pending_entries(clean, done)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(clean)} clean entries, {len(done)} already drafted, {len(todo)} to draft now")

    if args.dry_run:
        if todo:
            print(f"Model: {config.DRAFT_MODEL or '(DRAFT_MODEL not set)'}")
            for m in build_request_messages(todo[0]):
                print(f"--- {m['role']} ---\n{m['content']}")
        print("Dry run: no API calls made.")
        return 0
    if not todo:
        print("Nothing to do.")
        return 0

    model = config.DRAFT_MODEL
    if not model or not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY and DRAFT_MODEL in .env (see .env.example).", file=sys.stderr)
        return 2
    from openai import OpenAI  # imported late so --dry-run needs no API setup

    client = OpenAI()
    ok = failed = 0
    with ThreadPoolExecutor(max_workers=config.DRAFT_WORKERS) as pool:
        futures = {pool.submit(draft_one, client, model, e, config.DRAFT_MAX_RETRIES): e for e in todo}
        try:
            for fut in as_completed(futures):
                try:
                    append_jsonl(args.output, fut.result())
                    ok += 1
                except FatalDraftError as e:
                    for f in futures:
                        f.cancel()
                    print(f"Fatal API error, stopping: {e}", file=sys.stderr)
                    return 1
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print(f"FAILED {e}", file=sys.stderr)
                if (ok + failed) % 25 == 0:
                    print(f"  {ok + failed}/{len(todo)} done ({failed} failed)")
        except KeyboardInterrupt:
            for f in futures:
                f.cancel()
            print("Interrupted; progress is saved. Re-run to resume.")
            return 130
    print(f"Drafted {ok}, failed {failed}. Re-run to retry failures.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
