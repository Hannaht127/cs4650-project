from src.data.extend_train import select_new_train


def rec(i, text, t="idiom", tr="x"):
    return {"id": f"tr-{i:05d}", "turkish": text, "type": t, "english_translation": tr, "source": "llm_draft"}


def test_only_new_unseen_entries_are_added():
    train = [rec(1, "bir iki üç")]
    heldout = [rec(2, "dört beş altı"), rec(3, "yedi sekiz dokuz")]
    spot = ["tr-00004"]  # e.g. rejected in review: must not come back
    drafts = [rec(1, "bir iki üç"), rec(2, "dört beş altı"), rec(3, "yedi sekiz dokuz"),
              rec(4, "on onbir oniki"), rec(5, "yeni farklı söz"), rec(6, "boş", tr="")]
    new, dropped = select_new_train(drafts, train, heldout, spot)
    assert [r["id"] for r in new] == ["tr-00005"]
    assert dropped == []


def test_leakage_against_heldout_is_dropped():
    heldout = [rec(2, "ağzı kulaklarında çok sevinçli")]
    drafts = [rec(7, "Ağzı kulaklarında, çok sevinçli!"), rec(8, "tamamen başka bir şey")]
    new, dropped = select_new_train(drafts, [], heldout, [])
    assert [r["id"] for r in new] == ["tr-00008"]
    assert [r["id"] for r in dropped] == ["tr-00007"]


def test_output_is_sorted_and_marked_llm_draft():
    drafts = [rec(9, "a b c"), rec(5, "d e f")]
    new, _ = select_new_train(drafts, [], [], [])
    assert [r["id"] for r in new] == ["tr-00005", "tr-00009"]
    assert all(r["source"] == "llm_draft" for r in new)
