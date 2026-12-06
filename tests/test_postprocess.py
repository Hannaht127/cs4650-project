from src.inference.postprocess import (
    collapse_whitespace,
    first_nonempty_line,
    postprocess,
    remove_think,
    strip_prefix,
    strip_quotes,
)


# Rule 1: <think> blocks
def test_remove_think_block():
    assert remove_think("<think>\nhmm\n</think>\n\nKill two birds") == "\n\nKill two birds"


def test_remove_empty_think_block():
    assert postprocess("<think>\n\n</think>\n\nBetter late than never") == "Better late than never"


def test_remove_unclosed_think():
    assert postprocess("<think>I should consider") == ""


def test_remove_stray_close_think():
    assert postprocess("some reasoning</think>\nAnswer here") == "Answer here"


# Rule 2: first non-empty line
def test_first_nonempty_line():
    assert first_nonempty_line("\n  \nFirst line\nSecond line") == "First line"


def test_postprocess_drops_explanation_lines():
    raw = "Every cloud has a silver lining.\n\nThis proverb means that..."
    assert postprocess(raw) == "Every cloud has a silver lining."


def test_prompt_echo_then_marked_answer():
    # Real baseline output (tr-00071, pilot run)
    raw = ("If an English idiom or proverb with the same meaning exists, use it; otherwise, "
           "give a fluent, non-literal translation that preserves the meaning.\n\n"
           "English: A good horse does not run in a bad race.")
    assert postprocess(raw) == "A good horse does not run in a bad race."


def test_prompt_echo_then_unmarked_answer():
    raw = "Reply with the English translation only.\nBirds of a feather flock together."
    assert postprocess(raw) == "Birds of a feather flock together."


def test_marked_line_wins_over_earlier_line():
    assert postprocess("Here you go.\nTranslation: Speak of the devil") == "Speak of the devil"


def test_only_prompt_echo_gives_empty():
    assert postprocess("Translate the following Turkish idiom into natural English.") == ""


# Rule 3: prefixes
def test_strip_prefixes():
    assert strip_prefix("Translation: Hello") == "Hello"
    assert strip_prefix("English: Hello") == "Hello"
    assert strip_prefix("Answer: Hello") == "Hello"
    assert strip_prefix("english translation: Hello") == "Hello"
    assert strip_prefix("**Translation:** Hello") == "Hello"


def test_prefix_word_inside_text_is_kept():
    assert strip_prefix("Answer the call") == "Answer the call"


# Rule 4: quotes
def test_strip_quotes():
    assert strip_quotes('"Hello"') == "Hello"
    assert strip_quotes("'Hello'") == "Hello"
    assert strip_quotes("“Hello”") == "Hello"


def test_unmatched_quote_kept():
    assert strip_quotes('"Hello') == '"Hello'


def test_prefix_then_quotes():
    assert postprocess('Translation: "The early bird catches the worm."') == "The early bird catches the worm."


def test_quotes_then_prefix():
    assert postprocess('"Translation: Look before you leap"') == "Look before you leap"


# Rule 5: whitespace
def test_collapse_whitespace():
    assert collapse_whitespace("  a   b\t c  ") == "a b c"


def test_postprocess_empty():
    assert postprocess("") == ""
    assert postprocess(None) == ""
    assert postprocess("   \n\n ") == ""
