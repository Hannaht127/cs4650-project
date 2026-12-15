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


def test_latex_escape_handles_plus_minus_and_delta():
    from src.report.make_figures import latex_escape
    assert latex_escape("1.2 ± 0.3") == r"1.2 $\pm$ 0.3"
    assert latex_escape("ΔF1 50%") == r"$\Delta$F1 50\%"


def test_human_eval_rows_from_summary():
    from src.report.make_figures import human_eval_rows

    def block(n, a_base, a_ft, p):
        r = lambda m: {"n": n, "mean": m, "sd": 1.0}
        return {
            "n_items": n,
            "ratings": {"baseline": {"adequacy": r(a_base), "fluency": r(4.0)},
                        "lora_best": {"adequacy": r(a_ft), "fluency": r(4.5)}},
            "wilcoxon": {"adequacy": {"p_value": p}, "fluency": {"p_value": 0.2}},
            "literal": {"rate": {"baseline": 0.2, "lora_best": 0.1}, "mcnemar": {"p_value": 0.05}},
            "preference": {"wins": {"baseline": 3, "lora_best": 7}, "ties": 1, "sign_test_p": 0.0001},
        }

    summary = {"systems": {"baseline": "baseline", "finetuned": "lora_best"},
               "overall": block(10, 2.0, 3.0, 0.0001), "by_type": {"idiom": block(8, 2.0, 2.5, 0.01)}}
    rows = human_eval_rows(summary)
    assert len(rows) == 8  # 4 measures x (overall + 1 type)
    assert rows[0] == ["All (n=10)", "Adequacy (1-5)", "2.00 ± 1.00", "3.00 ± 1.00", "+1.00", "Wilcoxon p<0.001"]
    assert rows[1][-1] == "Wilcoxon p=0.200"
    assert rows[2][2:5] == ["20.0%", "10.0%", "-10.0 pp"]
    assert rows[3][2:] == ["3", "7", "ties 1", "sign test p<0.001"]
    assert rows[4][0] == "idiom (n=8)"
