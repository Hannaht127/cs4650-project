import numpy as np

from src.report import make_figures as mf


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    diffs = np.random.default_rng(0).normal(0.1, 0.2, 200)
    a = mf.paired_bootstrap_ci(diffs)
    assert a == mf.paired_bootstrap_ci(diffs)
    mean, lo, hi = a
    assert lo < mean < hi and abs(mean - diffs.mean()) < 1e-12


def test_markdown_and_latex_escaping():
    assert "a\\|b" in mf.md_table(["h"], [["a|b"]])
    tex = mf.latex_table(["h_1"], [["50% & more"]], caption="c")
    assert "h\\_1" in tex and "50\\% \\& more" in tex


def test_find_col_case_insensitive():
    assert mf._find_col(["Precision", "F1"], mf.METRIC_ALIASES["P"]) == "Precision"
    assert mf._find_col(["x"], mf.METRIC_ALIASES["P"]) is None


def _write_inputs(tmp_path, monkeypatch):
    from src import config
    from src.io_utils import write_jsonl

    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "res")
    monkeypatch.setattr(config, "PREDICTIONS_DIR", tmp_path / "pred")
    monkeypatch.setattr(config, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figs")
    monkeypatch.setattr(config, "TEST_PATH", tmp_path / "test.jsonl")
    monkeypatch.setattr(config, "TEST_UNVERIFIED_PATH", tmp_path / "test_unv.jsonl")
    monkeypatch.setattr(config, "TRAIN_PATH", tmp_path / "train.jsonl")
    monkeypatch.setattr(config, "VAL_PATH", tmp_path / "val.jsonl")
    monkeypatch.setattr(config, "CLEAN_PATH", tmp_path / "clean.jsonl")

    rng = np.random.default_rng(1)
    ids = [f"tr-{i:05d}" for i in range(40)]
    ref = [{"id": i, "turkish": f"söz {i}", "type": "idiom" if k % 2 else "proverb",
            "english_translation": f"ref {i}", "source": "human_verified"} for k, i in enumerate(ids)]
    write_jsonl(config.TEST_PATH, ref)
    for system, shift in (("baseline", 0.0), ("lora_best", 0.1)):
        scores = [{"id": i, "bertscore_p": 0.3 + shift + rng.normal(0, .05), "bertscore_r": 0.3 + shift,
                   "bertscore_f1": 0.3 + shift + rng.normal(0, .05), "chrf": 20 + 10 * shift * 10}
                  for i in ids]
        write_jsonl(config.RESULTS_DIR / "scores" / f"{system}_test.jsonl", scores)
        write_jsonl(config.PREDICTIONS_DIR / f"{system}_test.jsonl",
                    [{"id": i, "system": system, "raw_output": "x", "prediction": f"{system} {i}"} for i in ids])
    return config


def test_main_runs_end_to_end_and_skips_missing(tmp_path, monkeypatch, capsys):
    _write_inputs(tmp_path, monkeypatch)
    assert mf.main([]) == 0
    err = capsys.readouterr().err
    assert "WARNING" in err  # missing logs / sweep / human eval are skipped, not fatal
    main_md = (tmp_path / "tables" / "main_results.md").read_text(encoding="utf-8")
    assert "BERTScore F1" in main_md and "chrF" in main_md
    qual_md = (tmp_path / "tables" / "qualitative.md").read_text(encoding="utf-8")
    assert qual_md.count("| improved |") == 10 and qual_md.count("| worsened |") == 5
    assert (tmp_path / "figs" / "scores_by_type.png").exists()
    assert (tmp_path / "tables" / "main_results.tex").exists()
