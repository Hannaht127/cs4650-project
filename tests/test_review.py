import pytest
from openpyxl import load_workbook

from src.review.export_review import COLUMNS, build_workbook, select_spotcheck, to_row
from src.review.import_review import (ReviewError, apply_decision, build_test, clean_text,
                                      read_sheet, summarize, update_train, validate)


def rec(i, t="idiom", tr="draft", mn="draft meaning", src="llm_draft"):
    return {"id": f"tr-{i:05d}", "turkish": f"söz {i}", "tdk_meaning": "anlam", "type": t,
            "english_translation": tr, "english_meaning": mn, "source": src}


def row(i, decision="", ft="", fm="", **kw):
    return {"id": f"tr-{i:05d}", "decision": decision, "final_translation": ft,
            "final_meaning": fm, "turkish": f"söz {i}", **kw}


# --- export ------------------------------------------------------------------
def test_to_row_maps_draft_fields_and_leaves_editable_empty():
    r = to_row(rec(1, tr="to spill the beans", mn="to reveal a secret"))
    assert list(r) == COLUMNS
    assert r["draft_translation"] == "to spill the beans"
    assert r["draft_meaning"] == "to reveal a secret"
    assert r["decision"] is None and r["final_translation"] is None


def test_select_spotcheck_orders_by_id_and_rejects_missing():
    train = [rec(3), rec(1), rec(2)]
    assert [r["id"] for r in select_spotcheck(train, ["tr-00003", "tr-00001"])] == ["tr-00001", "tr-00003"]
    with pytest.raises(ValueError):
        select_spotcheck(train, ["tr-00009"])


def test_workbook_has_dropdown_frozen_header_and_guidelines(tmp_path):
    path = tmp_path / "r.xlsx"
    build_workbook([rec(1), rec(2)], "t").save(path)
    wb = load_workbook(path)
    ws = wb["Review"]
    assert [c.value for c in ws[1]] == COLUMNS
    assert ws.freeze_panes == "A2"
    assert ws.max_row == 3
    assert ws["C2"].alignment.wrap_text
    dv = ws.data_validations.dataValidation
    assert len(dv) == 1 and "accept,edit,reject" in dv[0].formula1
    assert "G2" in dv[0].sqref and "G3" in dv[0].sqref
    assert "Guidelines" in wb.sheetnames


def test_round_trip_through_excel(tmp_path):
    path = tmp_path / "r.xlsx"
    wb = build_workbook([rec(1), rec(2)], "t")
    ws = wb["Review"]
    ws["G2"], ws["G3"], ws["H3"] = "Accept", "edit", "  to let the cat\nout of the bag "
    wb.save(path)
    rows = read_sheet(path)
    assert [n for n, _ in rows] == [2, 3]
    dec, errors, _ = validate(rows, {r["id"]: r for r in [rec(1), rec(2)]}, "t")
    assert errors == []
    assert dec["tr-00001"]["decision"] == "accept"
    assert dec["tr-00002"]["final_translation"] == "to let the cat out of the bag"


# --- validation --------------------------------------------------------------
def test_clean_text_normalizes():
    assert clean_text(None) == ""
    assert clean_text(" a \n b ") == "a b"
    assert clean_text("ç") == "ç"  # NFC


def test_validate_reports_each_problem_with_row_number():
    expected = {r["id"]: r for r in [rec(i) for i in range(1, 8)]}
    rows = [
        (2, row(1, "")),                         # empty decision
        (3, row(2, "maybe")),                    # bad decision
        (4, row(3, "edit")),                     # edit without translation
        (5, row(4, "accept", ft="x")),           # accept with a final translation
        (6, row(99, "accept")),                  # unknown id
        (7, row(5, "accept")),
        (8, row(5, "reject")),                   # duplicate
        (9, {"id": "", "decision": "accept", "final_translation": "", "final_meaning": ""}),
    ]                                            # tr-00006, tr-00007 missing
    dec, errors, _ = validate(rows, expected, "s")
    text = "\n".join(errors)
    for needle in ("row 2 (tr-00001): decision is empty", "row 3 (tr-00002): decision 'maybe'",
                   "row 4 (tr-00003): decision is edit", "row 5 (tr-00004): decision is accept",
                   "row 6: id tr-00099", "row 8: id tr-00005 is a duplicate of row 7",
                   "row 9: id is empty", "tr-00006 is missing", "tr-00007 is missing"):
        assert needle in text
    assert list(dec) == ["tr-00005"]


def test_validate_warns_but_accepts_noop_edit_and_reject_with_text():
    expected = {r["id"]: r for r in [rec(1), rec(2)]}
    rows = [(2, row(1, "edit", ft="draft")), (3, row(2, "reject", ft="something"))]
    dec, errors, warnings = validate(rows, expected, "s")
    assert errors == [] and len(warnings) == 2 and len(dec) == 2


# --- applying decisions ------------------------------------------------------
def test_apply_decision():
    r = rec(1)
    assert apply_decision(r, {"decision": "reject"}) is None
    a = apply_decision(r, {"decision": "accept", "final_translation": "", "final_meaning": ""})
    assert a == {**r, "source": "human_verified"}
    e = apply_decision(r, {"decision": "edit", "final_translation": "new", "final_meaning": ""})
    assert e["english_translation"] == "new" and e["english_meaning"] == "draft meaning"
    assert e["source"] == "human_edited"
    e2 = apply_decision(r, {"decision": "edit", "final_translation": "new", "final_meaning": "m"})
    assert e2["english_meaning"] == "m"
    assert list(e2) == list(r)
    assert r["source"] == "llm_draft"


def test_build_test_keeps_order_and_drops_rejects():
    test = [rec(3), rec(1), rec(2)]
    dec = {"tr-00003": {"decision": "edit", "final_translation": "x"},
           "tr-00001": {"decision": "reject"},
           "tr-00002": {"decision": "accept"}}
    out = build_test(test, dec)
    assert [(r["id"], r["source"]) for r in out] == [("tr-00003", "human_edited"), ("tr-00002", "human_verified")]


def test_update_train_touches_only_spotcheck_items_and_is_idempotent():
    train = [rec(1), rec(2), rec(3), rec(4)]
    originals = {r["id"]: r for r in [rec(2), rec(3)]}
    dec = {"tr-00002": {"decision": "edit", "final_translation": "fixed", "final_meaning": ""},
           "tr-00003": {"decision": "reject"}}
    once = update_train(train, dec, originals)
    assert [r["id"] for r in once] == ["tr-00001", "tr-00002", "tr-00004"]
    assert once[0] is train[0] and once[2] is train[3]
    assert once[1]["english_translation"] == "fixed"
    assert update_train(once, dec, originals) == once


def test_update_train_reverting_an_edit_restores_the_draft():
    train = [rec(1, tr="fixed", src="human_edited")]
    out = update_train(train, {"tr-00001": {"decision": "accept"}}, {"tr-00001": rec(1)})
    assert out[0]["english_translation"] == "draft" and out[0]["source"] == "human_verified"


def test_update_train_errors_if_kept_item_was_already_removed():
    with pytest.raises(ReviewError):
        update_train([rec(1)], {"tr-00002": {"decision": "accept"}}, {"tr-00002": rec(2)})


def test_summarize_counts_and_accept_rate():
    recs = {r["id"]: r for r in [rec(1), rec(2), rec(3, t="proverb"), rec(4, t="proverb")]}
    dec = {"tr-00001": {"decision": "accept"}, "tr-00002": {"decision": "edit"},
           "tr-00003": {"decision": "accept"}, "tr-00004": {"decision": "reject"}}
    s = summarize(dec, recs)
    assert (s["total"], s["accept"], s["edit"], s["reject"]) == (4, 2, 1, 1)
    assert s["by_type"]["proverb"] == {"accept": 1, "edit": 0, "reject": 1}
    assert s["draft_accept_rate"] == round(2 / 3, 4)
