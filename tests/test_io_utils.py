from src.io_utils import append_jsonl, read_jsonl, write_jsonl


def test_roundtrip_preserves_unicode(tmp_path):
    p = tmp_path / "sub" / "a.jsonl"
    recs = [{"id": "1", "turkish": "İğne ile kuyu kazmak"}, {"id": "2", "turkish": "ışık"}]
    assert write_jsonl(p, recs) == 2
    assert "İğne" in p.read_text(encoding="utf-8")  # ensure_ascii=False
    assert read_jsonl(p) == recs


def test_append_single_and_many(tmp_path):
    p = tmp_path / "a.jsonl"
    append_jsonl(p, {"id": "1"})
    append_jsonl(p, [{"id": "2"}, {"id": "3"}])
    assert [r["id"] for r in read_jsonl(p)] == ["1", "2", "3"]


def test_read_skips_blank_lines(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"id": "1"}\n\n{"id": "2"}\n', encoding="utf-8")
    assert len(read_jsonl(p)) == 2
