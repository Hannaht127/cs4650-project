"""The one prompt used for both training and inference (owned by Person 1).

The model sees only the Turkish phrase and replies with the English translation only.
Changes to this file need a PR approved by all four people.
"""

from src.config import TYPES

SYSTEM_PROMPT = "You are a professional Turkish-to-English translator."

USER_TEMPLATE = (
    "Translate the following Turkish {kind} into natural English. "
    "If an English idiom or proverb with the same meaning exists, use it; "
    "otherwise give a fluent, non-literal translation that preserves the meaning. "
    "Reply with the English translation only.\n"
    "\n"
    "Turkish: {turkish}"
)


def build_messages(turkish: str, type: str) -> list:
    """Chat messages for one entry. `type` is "idiom" or "proverb"."""
    if type not in TYPES:
        raise ValueError(f"type must be one of {TYPES}, got {type!r}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(kind=type, turkish=turkish)},
    ]


def format_prompt(tokenizer, turkish: str, type: str) -> str:
    """Apply the chat template, ending at the assistant turn (thinking disabled)."""
    return tokenizer.apply_chat_template(
        build_messages(turkish, type),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
