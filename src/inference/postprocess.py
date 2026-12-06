"""Turn a model's raw_output into a clean prediction (owned by Person 2).

Rules, applied in this order:
1. remove any <think>...</think> block (and an unclosed <think> to the end);
2. keep the first non-empty line;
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


def first_nonempty_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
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
