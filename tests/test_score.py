import pytest

from src.eval.score import EMPTY, pair_predictions, summarize

REFS = [
    {"id": "tr-00001", "type": "idiom", "english_translation": "Spill the beans"},
    {"id": "tr-00002", "type": "proverb", "english_translation": "Haste makes waste"},
]


def test_pair_predictions_joins_by_id_and_marks_empty():
    preds = [
        {"id": "tr-00002", "system": "baseline", "prediction": "Hurry spoils things"},
        {"id": "tr-00001", "system": "baseline", "prediction": "   "},
    ]
    rows = pair_predictions(preds, REFS)
    by_id = {r["id"]: r for r in rows}
    assert by_id["tr-00001"]["prediction"] == EMPTY
    assert by_id["tr-00002"]["reference"] == "Haste makes waste"
    assert by_id["tr-00002"]["type"] == "proverb"


def test_pair_predictions_unknown_id_raises():
    with pytest.raises(ValueError):
        pair_predictions([{"id": "tr-99999", "prediction": "x"}], REFS)


def test_pair_predictions_duplicate_id_raises():
    preds = [{"id": "tr-00001", "prediction": "a"}, {"id": "tr-00001", "prediction": "b"}]
    with pytest.raises(ValueError):
        pair_predictions(preds, REFS)


def test_summarize_overall_and_by_type():
    rows = [
        {"id": "1", "type": "idiom", "prediction": "a", "bertscore_p": 0.2, "bertscore_r": 0.4, "bertscore_f1": 0.3, "chrf": 50.0},
        {"id": "2", "type": "idiom", "prediction": EMPTY, "bertscore_p": 0.0, "bertscore_r": 0.0, "bertscore_f1": 0.1, "chrf": 10.0},
        {"id": "3", "type": "proverb", "prediction": "c", "bertscore_p": 0.6, "bertscore_r": 0.8, "bertscore_f1": 0.5, "chrf": 30.0},
    ]
    s = summarize(rows, "baseline", "pilot")
    assert s["n"] == 3 and s["n_empty"] == 1
    assert s["overall"]["chrf"] == pytest.approx(30.0)
    assert s["by_type"]["idiom"]["bertscore_f1"] == pytest.approx(0.2)
    assert s["by_type"]["proverb"]["n"] == 1
