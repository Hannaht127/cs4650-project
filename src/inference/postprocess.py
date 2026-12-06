"""Turn a model's raw_output into a clean prediction (owned by Person 2).

Rules, applied in this order:
1. remove any <think>...</think> block (and an unclosed <think> to the end);
2. keep the first non-empty line (a line marked "English:"/"Translation:" wins,
   and lines that echo the prompt instructions are skipped);
3. strip prefixes such as "Translation:", "English:" and "Answer:";
4. strip surrounding quotes;
5. collapse whitespace.
Steps 3 and 4 repeat until nothing changes, so 'Translation: "x"' and
'"Translation: x"' both become 'x'.
"""

import re

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE = re.compile(r"\A.*?</think>", re.DOTALL | re.IGNORECASE)

_PREFIX = re.compile(
    r"^\s*\**\s*"
    r"(?:english\s+translation|translation|english|answer|output|response)"
    r"\s*\**\s*[:\-–—]\s*\**\s*",
    re.IGNORECASE,
)

# Phrases from the prompt that the model sometimes repeats before answering.
_ECHO_MARKERS = (
    "translate the following turkish",
    "if an english idiom or proverb",
    "fluent, non-literal translation",
    "reply with the english translation only",
    "you are a professional turkish-to-english translator",
)

_QUOTE_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),  # “ ”
    ("‘", "’"),  # ‘ ’
    ("«", "»"),  # « »
    ("`", "`"),
)


def remove_think(text: str) -> str:
    """Remove <think>...</think> blocks, a stray leading </think>, and an unclosed <think>."""
    text = _THINK_BLOCK.sub("", text)
    text = _THINK_CLOSE.sub("", text)  # output started mid-thought
    text = _THINK_OPEN.sub("", text)  # thinking cut off by max_new_tokens
    return text


def is_prompt_echo(line: str) -> bool:
    """True if the line repeats the instructions from src/prompts.py."""
    low = line.lower()
    return any(m in low for m in _ECHO_MARKERS)


def first_nonempty_line(text: str) -> str:
    """Pick the answer line.

    A line that starts with an answer prefix ("English:", "Translation:", ...)
    wins, because the model marked it as the answer. Otherwise take the first
    non-empty line that is not an echo of the prompt instructions.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in lines:
        if _PREFIX.match(line) and strip_prefix(line):
            return line
    for line in lines:
        if not is_prompt_echo(line):
            return line
    return ""


def strip_prefix(text: str) -> str:
    return _PREFIX.sub("", text, count=1).strip()


def strip_quotes(text: str) -> str:
    text = text.strip()
    for left, right in _QUOTE_PAIRS:
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            return text[len(left): -len(right)].strip()
    return text


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def postprocess(raw_output: str) -> str:
    """Apply every rule to one raw model output. Returns "" if nothing is left."""
    if raw_output is None:
        return ""
    text = remove_think(raw_output)
    text = first_nonempty_line(text)
    text = collapse_whitespace(text)
    while True:
        new = strip_quotes(strip_prefix(text))
        if new == text:
            break
        text = new
    return collapse_whitespace(text)


def main(argv=None):
    """Re-clean an existing predictions file from its raw_output (no GPU needed).

    python -m src.inference.postprocess --system baseline --split pilot
    """
    import argparse

    from src.config import PREDICTIONS_DIR
    from src.io_utils import read_jsonl, write_jsonl

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--system", required=True)
    p.add_argument("--split", required=True)
    args = p.parse_args(argv)

    path = PREDICTIONS_DIR / f"{args.system}_{args.split}.jsonl"
    records = read_jsonl(path)
    changed = 0
    for r in records:
        new = postprocess(r["raw_output"])
        if new != r["prediction"]:
            changed += 1
            print(f"{r['id']}: {r['prediction']!r} -> {new!r}")
        r["prediction"] = new
    write_jsonl(path, records)
    print(f"Re-cleaned {path}: {changed} of {len(records)} predictions changed")


if __name__ == "__main__":
    main()
