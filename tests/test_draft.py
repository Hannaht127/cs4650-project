import json

import pytest

from src.data.draft_translations import build_request_messages, draft_one, make_record, parse_response, pending_entries

ENTRY = {"id": "tr-00001", "turkish": "Ağzı kulaklarında", "tdk_meaning": "Çok sevinçli.", "type": "idiom"}


def test_parse_response_plain_and_fenced():
    good = {"translation": "Grinning from ear to ear", "meaning": "Very happy.", "has_english_equivalent": True}
    assert parse_response(json.dumps(good))["translation"] == "Grinning from ear to ear"
    assert parse_response("```json\n" + json.dumps(good) + "\n```")["has_english_equivalent"] is True


@pytest.mark.parametrize("bad", ["", "not json", "[]", '{"translation": "x"}', '{"translation": "", "meaning": "m"}'])
def test_parse_response_rejects_bad(bad):
    with pytest.raises(Exception):
        parse_response(bad)


def test_make_record_matches_shared_format():
    rec = make_record(ENTRY, {"translation": "t", "meaning": "m", "has_english_equivalent": False})
    assert list(rec) == ["id", "turkish", "tdk_meaning", "type", "english_translation", "english_meaning", "source"]
    assert rec["source"] == "llm_draft"


def test_request_mentions_phrase_and_meaning():
    text = build_request_messages(ENTRY)[1]["content"]
    assert "Ağzı kulaklarında" in text and "Çok sevinçli." in text and "has_english_equivalent" in text


def test_pending_skips_done_and_is_stable():
    clean = [{"id": f"tr-{i:05d}", "turkish": "x", "type": "idiom"} for i in range(1, 50)]
    first = pending_entries(clean, set())
    again = pending_entries(clean, set())
    assert first == again and len(first) == 49
    done = {e["id"] for e in first[:10]}
    rest = pending_entries(clean, done)
    assert rest == first[10:]  # resuming continues the same order


class _Resp:
    def __init__(self, content):
        self.choices = [type("C", (), {"message": type("M", (), {"content": content})()})()]


class _Client:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0
        self.chat = type("Chat", (), {"completions": self})()

    def create(self, **kwargs):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return _Resp(out)


def test_draft_one_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("src.data.draft_translations.time.sleep", lambda s: None)
    good = json.dumps({"translation": "t", "meaning": "m", "has_english_equivalent": False})
    client = _Client([RuntimeError("boom"), "garbage", good])
    rec = draft_one(client, "model", ENTRY, max_retries=5)
    assert rec["english_translation"] == "t" and client.calls == 3


def test_draft_one_gives_up(monkeypatch):
    monkeypatch.setattr("src.data.draft_translations.time.sleep", lambda s: None)
    client = _Client([RuntimeError("x")] * 3)
    with pytest.raises(RuntimeError):
        draft_one(client, "model", ENTRY, max_retries=3)
