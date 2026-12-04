import pandas as pd
import pytest

from src.data.clean import clean_frame, dedupe_key, detect_columns, normalize_text, turkish_lower


def test_turkish_lower():
    assert turkish_lower("IŞIK") == "ışık"
    assert turkish_lower("İNCİ") == "inci"


def test_normalize_text():
    assert normalize_text("  <b>Ağzı</b>   &amp; burnu  ") == "Ağzı & burnu"
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""
    # NFC: decomposed ı + combining marks compose
    assert normalize_text("ü") == "ü"


def test_dedupe_key_ignores_case_and_punctuation():
    assert dedupe_key("Işık, saçmak!") == dedupe_key("IŞIK saçmak")
    assert dedupe_key("İş") != dedupe_key("Iş")  # İ->i, I->ı


def _df():
    return pd.DataFrame({
        "Deyim/Atasözü": ["Damlaya damlaya göl olur.", "damlaya damlaya göl olur", "Ağzı kulaklarında",
                          "", "Bilinmeyen sözcük"],
        "Anlam": ["Küçük birikimler büyür.", "x", "Çok sevinçli.", "boş", "?"],
        "Tür": ["Atasözü", "Atasözü", "Deyim", "Deyim", "Başka"],
    })


def test_detect_columns_auto():
    cols = detect_columns(_df())
    assert cols == {"type": "Tür", "meaning": "Anlam", "phrase": "Deyim/Atasözü"}


def test_detect_columns_override_and_bad_override():
    cols = detect_columns(_df(), {"phrase": "Anlam", "meaning": "Deyim/Atasözü"})
    assert cols["phrase"] == "Anlam" and cols["type"] == "Tür"
    with pytest.raises(KeyError):
        detect_columns(_df(), {"phrase": "nope"})


def test_detect_columns_length_fallback():
    df = pd.DataFrame({"a": ["kısa söz", "bir söz"], "b": ["çok uzun bir açıklama cümlesi burada", "başka uzun açıklama"],
                       "c": ["Deyim", "Atasözü"]})
    assert detect_columns(df) == {"type": "c", "phrase": "a", "meaning": "b"}


def test_clean_frame():
    df = _df()
    records, stats = clean_frame(df, detect_columns(df))
    assert [r["id"] for r in records] == ["tr-00001", "tr-00002"]
    assert records[0] == {"id": "tr-00001", "turkish": "Damlaya damlaya göl olur.",
                          "tdk_meaning": "Küçük birikimler büyür.", "type": "proverb"}
    assert records[1]["type"] == "idiom"
    assert stats["duplicates_removed"] == 1
    assert stats["empty_dropped"] == 1
    assert stats["unknown_type_dropped"] == 1


def test_id_column_is_never_the_phrase():
    df = pd.DataFrame({"soz_id": ["1", "2"], "sozum": ["a'dan z'ye", "aba gibi"],
                       "anlami": ["baştan aşağı, tamamen", "kaba ve kalın kumaş"], "turu2": ["Deyim", "Deyim"]})
    assert detect_columns(df) == {"type": "turu2", "meaning": "anlami", "phrase": "sozum"}
