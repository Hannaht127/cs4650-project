import pytest

from src.prompts import build_messages, format_prompt


def test_build_messages_exact_text():
    msgs = build_messages("Damlaya damlaya göl olur", "proverb")
    assert msgs[0] == {"role": "system", "content": "You are a professional Turkish-to-English translator."}
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"] == (
        "Translate the following Turkish proverb into natural English. "
        "If an English idiom or proverb with the same meaning exists, use it; "
        "otherwise give a fluent, non-literal translation that preserves the meaning. "
        "Reply with the English translation only.\n\nTurkish: Damlaya damlaya göl olur"
    )


def test_idiom_wording():
    assert "Turkish idiom into" in build_messages("x", "idiom")[1]["content"]


def test_bad_type_rejected():
    with pytest.raises(ValueError):
        build_messages("x", "saying")


def test_format_prompt_uses_template_args():
    class Tok:
        def apply_chat_template(self, messages, **kwargs):
            self.messages, self.kwargs = messages, kwargs
            return "PROMPT"

    tok = Tok()
    assert format_prompt(tok, "x", "idiom") == "PROMPT"
    assert tok.kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    assert tok.messages == build_messages("x", "idiom")
