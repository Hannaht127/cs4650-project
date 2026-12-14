import pytest
from openpyxl import load_workbook

from src.humaneval.analyze import (analyze, consistency, mcnemar_exact, parse_row,
                                   percent_agreement, quadratic_weighted_kappa, sign_test,
                                   spearman, unblind, validate, wilcoxon_paired)
from src.humaneval.build_sheet import COLUMNS, EMPTY_OUTPUT, build_workbook, make_rows

SYSTEMS = ("baseline", "lora_best")


def item(i, t="idiom"):
    return {"id": f"tr-{i:05d}", "turkish": f"söz {i}", "tdk_meaning": "anlam", "type": t,
            "english_translation": "REFERENCE", "english_meaning": "m", "source": "human_verified"}


def preds_for(test):
    return {s: {r["id"]: {"id": r["id"], "system": s, "raw_output": "", "prediction": f"{s} {r['id']}"}
                for r in test} for s in SYSTEMS}


# --- build_sheet -------------------------------------------------------------------
def test_make_rows_is_blind_balanced_and_has_swapped_repeats():
    test = [item(i) for i in range(1, 41)]
    rows, key = make_rows(test, preds_for(test), SYSTEMS, n_repeats=5)
    assert len(rows) == 45 and [r["row_id"] for r in rows] == [f"R{i:03d}" for i in range(1, 46)]
    text = " ".join(str(v) for r in rows for k, v in r.items() if k != "output_A" and k != "output_B")
    assert "REFERENCE" not in text and "tr-" not in text
    repeats = {rid: k for rid, k in key.items() if k["repeat_of"]}
    assert len(repeats) == 5
    for rid, k in repeats.items():
        orig = key[k["repeat_of"]]
        assert orig["id"] == k["id"] and orig["repeat_of"] is None
        assert (k["A"], k["B"]) == (orig["B"], orig["A"])
    for r in rows:
        k = key[r["row_id"]]
        assert r["output_A"] == f"{k['A']} {k['id']}" and r["output_B"] == f"{k['B']} {k['id']}"
    firsts = [k["A"] for k in key.values() if not k["repeat_of"]]
    assert set(firsts) == set(SYSTEMS)


def test_make_rows_is_deterministic():
    test = [item(i) for i in range(1, 30)]
    assert make_rows(test, preds_for(test), SYSTEMS, 5) == make_rows(test, preds_for(test), SYSTEMS, 5)


def test_make_rows_errors_on_missing_predictions_and_marks_empty_outputs():
    test = [item(1), item(2)]
    preds = preds_for(test)
    del preds["lora_best"]["tr-00002"]
    with pytest.raises(ValueError, match="lora_best"):
        make_rows(test, preds, SYSTEMS, 0)
    preds = preds_for(test)
    preds["baseline"]["tr-00001"]["prediction"] = "  "
    rows, key = make_rows(test, preds, SYSTEMS, 0)
    row = next(r for r in rows if key[r["row_id"]]["id"] == "tr-00001")
    side = "A" if key[row["row_id"]]["A"] == "baseline" else "B"
    assert row[f"output_{side}"] == EMPTY_OUTPUT


def test_workbook_has_dropdowns_and_rubric(tmp_path):
    test = [item(i) for i in range(1, 6)]
    rows, _ = make_rows(test, preds_for(test), SYSTEMS, 1)
    path = tmp_path / "s.xlsx"
    build_workbook(rows).save(path)
    wb = load_workbook(path)
    ws = wb["Ratings"]
    assert [c.value for c in ws[1]] == COLUMNS
    assert ws.max_row == 7
    assert len(ws.data_validations.dataValidation) == 9
    assert "Rubric" in wb.sheetnames


# --- analyze: validation --------------------------------------------------------
def full_row(rid="R001", **over):
    row = {"row_id": rid, "adequacy_A": "4", "fluency_A": "5", "literal_A": "no", "error_type_A": "none",
           "adequacy_B": "2", "fluency_B": "3", "literal_B": "Yes", "error_type_B": "literal",
           "preference": "a", "comment": ""}
    row.update(over)
    return row


def test_parse_row_accepts_and_normalizes():
    p, errs = parse_row(full_row())
    assert errs == []
    assert p["adequacy_A"] == 4 and p["literal_B"] is True and p["preference"] == "A"


def test_parse_row_reports_every_bad_field():
    p, errs = parse_row(full_row(adequacy_A="6", fluency_B="", literal_A="maybe",
                                 error_type_B="typo", preference=""))
    assert p is None and len(errs) == 5


def test_validate_row_numbers_duplicates_and_missing():
    rows = [(2, full_row("R001")), (3, full_row("R001")), (4, full_row("R009")),
            (5, full_row("R002", adequacy_A=""))]
    parsed, errs = validate(rows, {"R001", "R002", "R003"})
    text = "\n".join(errs)
    assert "row 3: row_id R001 is a duplicate of row 2" in text
    assert "row 4: row_id 'R009'" in text
    assert "row 5 (R002): adequacy_A is empty" in text
    assert "R003 is missing" in text
    assert list(parsed) == ["R001"]


# --- analyze: statistics --------------------------------------------------------
def test_wilcoxon_handles_all_ties_and_real_differences():
    assert wilcoxon_paired([3, 3, 3], [3, 3, 3])["p_value"] == 1.0
    r = wilcoxon_paired([5] * 12, [2] * 12)
    assert r["mean_diff"] == 3 and r["p_value"] < 0.01


def test_mcnemar_exact():
    r = mcnemar_exact([True] * 10 + [False] * 5, [False] * 10 + [False] * 5)
    assert (r["only_baseline"], r["only_finetuned"]) == (10, 0)
    assert r["p_value"] == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar_exact([False, True], [False, True])["p_value"] == 1.0


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(10, 0) == pytest.approx(2 * 0.5 ** 10)


def test_agreement_and_quadratic_weighted_kappa():
    assert percent_agreement([1, 2, 3], [1, 2, 4]) == pytest.approx(2 / 3)
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [2, 2, 3, 4, 4]) == pytest.approx(6 / 7)
    assert quadratic_weighted_kappa([3, 3], [3, 3]) is None


def test_spearman_degenerate_inputs():
    assert spearman([1, 2], [1, 2])["rho"] is None
    assert spearman([1, 1, 1], [1, 2, 3])["rho"] is None
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4])["rho"] == pytest.approx(1.0)


# --- analyze: end to end on a tiny example --------------------------------------
def test_unblind_and_analyze_end_to_end():
    key = {
        "R001": {"id": "tr-00001", "A": "baseline", "B": "lora_best", "repeat_of": None},
        "R002": {"id": "tr-00002", "A": "lora_best", "B": "baseline", "repeat_of": None},
        "R003": {"id": "tr-00001", "A": "lora_best", "B": "baseline", "repeat_of": "R001"},
    }
    parsed = {
        # tr-00001: baseline (A) = 2, lora (B) = 4, prefer B (lora)
        "R001": parse_row(full_row("R001", adequacy_A="2", adequacy_B="4", literal_A="yes",
                                   literal_B="no", error_type_A="literal", error_type_B="none",
                                   preference="B"))[0],
        # tr-00002: lora (A) = 5, baseline (B) = 3, prefer A (lora)
        "R002": parse_row(full_row("R002", adequacy_A="5", adequacy_B="3", literal_B="no",
                                   error_type_B="none", preference="A"))[0],
        # repeat of tr-00001 with sides swapped: lora (A) = 4, baseline (B) = 2, prefer A (lora)
        "R003": parse_row(full_row("R003", adequacy_A="4", adequacy_B="2", literal_A="no",
                                   literal_B="yes", error_type_A="none", error_type_B="literal",
                                   preference="A"))[0],
    }
    items = unblind(parsed, key)
    assert items["R001"]["winner"] == "lora_best" and items["R003"]["winner"] == "lora_best"
    assert items["R002"]["by_system"]["lora_best"]["adequacy"] == 5

    types = {"tr-00001": "idiom", "tr-00002": "proverb"}
    f1 = {"baseline": {"tr-00001": 0.1, "tr-00002": 0.3}, "lora_best": {"tr-00001": 0.6, "tr-00002": 0.9}}
    summary, df = analyze(items, types, SYSTEMS, f1)

    assert len(df) == 4 and set(df.columns) >= {"id", "system", "adequacy", "fluency", "type"}
    o = summary["overall"]
    assert o["n_items"] == 2  # repeat excluded from main analysis
    assert o["ratings"]["lora_best"]["adequacy"]["mean"] == 4.5
    assert o["ratings"]["baseline"]["adequacy"]["mean"] == 2.5
    assert o["wilcoxon"]["adequacy"]["mean_diff"] == 2.0
    assert o["preference"]["wins"] == {"baseline": 0, "lora_best": 2} and o["preference"]["ties"] == 0
    assert o["literal"]["count"] == {"baseline": 1, "lora_best": 0}
    assert summary["error_types"]["baseline"]["literal"] == 1
    assert set(summary["by_type"]) == {"idiom", "proverb"}
    c = summary["consistency"]
    assert c["n_repeated_items"] == 1
    assert c["adequacy"]["percent_agreement"] == 1.0 and c["preference"]["percent_agreement"] == 1.0
    assert summary["bertscore_f1_vs_adequacy_spearman"]["pooled"]["n"] == 4
    assert consistency(items, SYSTEMS)["literal"]["percent_agreement"] == 1.0
